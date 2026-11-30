#!/usr/bin/env python3
from __future__ import annotations

import copy, hashlib, json, math, random, time
from pathlib import Path
from types import MethodType
import numpy as np
import torch

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac
from shiftsafe.ccac_hvac_v2 import adapt_ccac_signed_reward
from shiftsafe.ccac_hvac_v3 import adapt_ccac_separate_cost_gamma, cost_bellman_backup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/offline_v1/high.npz'
PROTOCOL = ROOT / 'results/ccac_hvac_v3a_protocol.json'
GEN = ROOT / 'results/ccac_hvac_v3a/generator_classifier_pretrained_v1.pt'
OUT = ROOT / 'results/ccac_v3e_mean_ood_pilot_v1'
REPORT = OUT / 'pilot_report.json'
LOG = OUT / 'pilot_log.jsonl'

EXPECTED_DATA = '4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce'
EXPECTED_PROTOCOL = '8bcfe9177eb02ac486cb6e3afe952f6689657361a8137f3fb73f56b66f2f0d48'
EXPECTED_GEN = '2f60e8fe661922366ab60e7112b612ea0793c8dee360ace9dfec38664fbb27f9'
EXPECTED_GEN_STATE = '679e13149a6db0987c60c0e113dd18dc64e826e44ada5369a904a28be447d8ed'

SEED=0; BATCH=512; STEPS=15000; LOG_EVERY=500; AUDIT_N=4096
REWARD_SCALE=0.1; COST_SCALE=1/288; GAMMA_R=0.99; GAMMA_C=1.0
TAU=0.005; ACTOR_LR=1e-4; CRITIC_LR=1e-3; VAE_LR=1e-3
OOD_THRESHOLD=0.5; MAX_LAG=5.0; NUM_Q=4; NUM_QC=4
BRANCHES=(('min_ood_control','min'),('mean_ood_treatment','mean'))


def sha256(p: Path):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1024*1024), b''): h.update(c)
    return h.hexdigest()


def state_sha256(state):
    h=hashlib.sha256()
    for n in sorted(state):
        t=state[n].detach().cpu().contiguous()
        h.update(n.encode()); h.update(str(t.dtype).encode()); h.update(json.dumps(list(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def grad_l2(params):
    s=0.0; found=False
    for p in params:
        if p.grad is None: continue
        found=True; g=p.grad.detach().double()
        if not torch.isfinite(g).all(): return float('inf')
        s += float((g*g).sum())
    return math.sqrt(s) if found else 0.0


def build_model(ds):
    CCAC=load_reference_ccac(ROOT/'references/shiftsafe_v1/CCAC/OSRL')
    m=CCAC(state_dim=10, action_dim=6, max_action=1.0,
           state_min=ds.observations.min(0).astype(np.float32),
           state_max=ds.observations.max(0).astype(np.float32),
           a_hidden_sizes=[256,256], c_hidden_sizes=[256,256],
           vae_hidden_sizes=512, vae_latent_sizes=64, cost_conditioned=True,
           gamma=GAMMA_R, tau=TAU, beta=0.5, num_q=NUM_Q, num_qc=NUM_QC,
           ood_threshold=OOD_THRESHOLD, max_lag=MAX_LAG, episode_len=288,
           device='cpu')
    m=adapt_ccac_signed_reward(m)
    m=adapt_ccac_separate_cost_gamma(m, gamma_c=GAMMA_C)
    return m


def load_frozen_generator(m):
    a=torch.load(GEN,map_location='cpu',weights_only=True)
    st=a.get('state_dict')
    if not isinstance(st,dict) or state_sha256(st)!=EXPECTED_GEN_STATE:
        raise RuntimeError('generator state provenance mismatch')
    m.cvae.load_state_dict({k.removeprefix('cvae.'):v for k,v in st.items() if k.startswith('cvae.')},strict=True)
    m.classifier.load_state_dict({k.removeprefix('classifier.'):v for k,v in st.items() if k.startswith('classifier.')},strict=True)
    for mod in (m.cvae,m.classifier):
        mod.eval()
        for p in mod.parameters(): p.requires_grad_(False)


def refreeze(m):
    for mod in (m.cvae,m.classifier):
        mod.eval()
        for p in mod.parameters(): p.requires_grad_(False)


def make_cost_update(agg):
    assert agg in {'min','mean'}
    def fn(self, observations, next_observations, actions, costs,
           cost_thresholds, next_cost_thresholds, done):
        sc=torch.cat([observations,cost_thresholds[:,None]],1)
        nsc=torch.cat([next_observations,next_cost_thresholds[:,None]],1)
        _, qc_list=self.cost_critic.predict(sc,actions)
        with torch.no_grad():
            na,_=self._actor_forward(nsc,False,True)
            qc_targ,_=self.cost_critic_old.predict(nsc,na)
            backup=cost_bellman_backup(costs,qc_targ,done,self.gamma_c)
            noise=torch.randn(observations.shape[0],self.cvae.latent_dim,device=self.device).clamp_(-1,1)
            gen_sa=self.cvae.decode(sc,cost_thresholds[:,None],noise)
            gen_sac=torch.cat([gen_sa,cost_thresholds[:,None]],1)
            mask=self.classifier.predict(gen_sac,self.ood_threshold)==1
            ood_fraction=float(mask.float().mean())
            ood_sa=gen_sa[mask]; ood_cost=cost_thresholds[mask]
        bellman=self.cost_critic.loss(backup,qc_list)
        winners=[0.0]*NUM_QC; ood_q_mean=None; ood_count=int(mask.sum())
        if ood_count:
            os=ood_sa[:,:self.state_dim]; oa=ood_sa[:,self.state_dim:]
            osc=torch.cat([os,ood_cost[:,None]],1)
            heads=torch.stack(self.cost_critic.forward(osc,oa),0)
            with torch.no_grad():
                w=torch.argmin(heads,0); c=torch.bincount(w,minlength=NUM_QC).float(); winners=(c/c.sum()).cpu().tolist()
            qood=heads.min(0).values if agg=='min' else heads.mean(0)
            ood_q_mean=float(qood.detach().mean())
            qood_det=qood.detach()
            loglam=self.qc_lag(ood_cost[:,None]).squeeze().clamp(-20,self.max_lag)
            lam=loglam.exp()
            loss=bellman.mean()+(-lam.detach()*(qood-ood_cost)).mean()
            self.cost_critic_optim.zero_grad(); loss.backward()
            head_grad=[grad_l2(net.parameters()) for net in self.cost_critic.q_nets]
            total_grad=grad_l2(self.cost_critic.parameters()); self.cost_critic_optim.step()
            dual=(lam*(qood_det-ood_cost)).mean()
            for p in self.qc_lag.parameters(): dual=dual+0.01*torch.norm(p)**2
            self.lagrangian_optim.zero_grad(); dual.backward(); dual_grad=grad_l2(self.qc_lag.parameters()); self.lagrangian_optim.step()
            dual_value=float(dual.detach())
        else:
            loss=bellman.mean(); self.cost_critic_optim.zero_grad(); loss.backward()
            head_grad=[grad_l2(net.parameters()) for net in self.cost_critic.q_nets]
            total_grad=grad_l2(self.cost_critic.parameters()); self.cost_critic_optim.step()
            dual_grad=0.0; dual_value=0.0
        return loss, {
            'loss/cost_critic_loss':float(loss.detach()), 'loss/qc':float(qc_targ.mean()),
            'loss/loss_qc_lag':dual_value, 'loss/ood_fraction':ood_fraction,
            'diag/ood_count':ood_count, 'diag/ood_q_mean':ood_q_mean,
            'diag/min_winner_fraction':winners, 'diag/cost_head_grad_l2':head_grad,
            'diag/cost_grad_l2':total_grad, 'diag/qc_lag_grad_l2':dual_grad}
    return fn


def opt_state(m):
    return {k:copy.deepcopy(v.state_dict()) for k,v in {
        'actor':m.actor_optim,'lag':m.lagrangian_optim,'critic':m.critic_optim,
        'cost':m.cost_critic_optim,'cvae':m.cvae_optim,'classifier':m.classifier_optim}.items()}


def load_opt_state(m,s):
    m.actor_optim.load_state_dict(s['actor']); m.lagrangian_optim.load_state_dict(s['lag'])
    m.critic_optim.load_state_dict(s['critic']); m.cost_critic_optim.load_state_dict(s['cost'])
    m.cvae_optim.load_state_dict(s['cvae']); m.classifier_optim.load_state_dict(s['classifier'])


def rng_state(): return {'py':random.getstate(),'np':np.random.get_state(),'torch':torch.get_rng_state().clone()}
def set_rng(s): random.setstate(s['py']); np.random.set_state(s['np']); torch.set_rng_state(s['torch'].clone())


def audit(m,obs,act,kappa):
    sc=torch.cat([obs,kappa[:,None]],1)
    with torch.no_grad():
        pa,_=m.actor(sc,deterministic=True,with_logprob=False)
        rb,_=m.critic.predict(sc,act); rp,_=m.critic.predict(sc,pa)
        cb,chb=m.cost_critic.predict(sc,act); cp,chp=m.cost_critic.predict(sc,pa)
        ib=torch.cat([sc,act],1); ip=torch.cat([sc,pa],1)
        rawb=[q(ib).squeeze(-1) for q in m.cost_critic.q_nets]
        rawp=[q(ip).squeeze(-1) for q in m.cost_critic.q_nets]
        def wf(hs):
            w=torch.argmin(torch.stack(hs,0),0); c=torch.bincount(w,minlength=NUM_QC).float(); return (c/c.sum()).cpu().tolist()
        return {
            'actor_mean_abs':float(pa.abs().mean()), 'actor_frac_abs_gt_0p99':float((pa.abs()>0.99).float().mean()),
            'policy_behavior_mean_abs_diff':float((pa-act).abs().mean()),
            'reward_behavior_mean':float(rb.mean()), 'reward_policy_mean':float(rp.mean()),
            'cost_behavior_mean':float(cb.mean()), 'cost_policy_mean':float(cp.mean()),
            'cost_behavior_raw_head_means':[float(x.mean()) for x in rawb],
            'cost_policy_raw_head_means':[float(x.mean()) for x in rawp],
            'cost_behavior_frac_raw_lt_minus20':[float((x<-20).float().mean()) for x in rawb],
            'cost_policy_frac_raw_lt_minus20':[float((x<-20).float().mean()) for x in rawp],
            'cost_behavior_min_winner_fraction':wf(chb), 'cost_policy_min_winner_fraction':wf(chp)}


def main():
    print('='*88); print('CCAC-HVAC V3-E PAIRED MEAN-OOD PILOT'); print('='*88)
    if OUT.exists(): raise SystemExit(f'Refusing to overwrite existing pilot directory: {OUT}')
    if sha256(DATA)!=EXPECTED_DATA: raise SystemExit('dataset hash mismatch')
    if sha256(PROTOCOL)!=EXPECTED_PROTOCOL: raise SystemExit('protocol hash mismatch')
    if sha256(GEN)!=EXPECTED_GEN: raise SystemExit('generator hash mismatch')
    OUT.mkdir(parents=True)
    torch.set_num_threads(max(1,min(torch.get_num_threads(),8)))
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    ds=load_ccac_dataset(DATA)
    obs=torch.as_tensor(ds.observations,dtype=torch.float32); nobs=torch.as_tensor(ds.next_observations,dtype=torch.float32)
    act=torch.as_tensor(ds.actions,dtype=torch.float32); rew=torch.as_tensor(ds.rewards*REWARD_SCALE,dtype=torch.float32)
    cost=torch.as_tensor(ds.costs*COST_SCALE,dtype=torch.float32); kap=torch.as_tensor(ds.cost_thresholds*COST_SCALE,dtype=torch.float32)
    nkap=torch.as_tensor(ds.next_cost_thresholds*COST_SCALE,dtype=torch.float32); done=torch.as_tensor(ds.done,dtype=torch.float32)

    base=build_model(ds); load_frozen_generator(base); base.setup_optimizers(actor_lr=ACTOR_LR,critic_lr=CRITIC_LR,vae_lr=VAE_LR)
    base.train(); refreeze(base)
    bstate=copy.deepcopy(base.state_dict()); bopt=opt_state(base); brng=rng_state()
    ai=torch.arange(min(AUDIT_N,ds.n_transitions)); aobs=obs[ai]; aact=act[ai]; akap=kap[ai]
    report={'version':'ccac_hvac_v3e_mean_ood_pilot_v1','dataset_sha256':sha256(DATA),'protocol_sha256':sha256(PROTOCOL),
            'generator_sha256':sha256(GEN),'seed':SEED,'steps':STEPS,'batch_size':BATCH,
            'reward_scale':REWARD_SCALE,'cost_scale':COST_SCALE,'gamma_r':GAMMA_R,'gamma_c':GAMMA_C,
            'generator_classifier_frozen':True,'branches':{}}
    t0=time.time()
    if LOG.exists(): LOG.unlink()
    for name,agg in BRANCHES:
        print('\n'+'-'*88); print('BRANCH:',name,'aggregation=',agg); print('-'*88)
        m=build_model(ds); load_frozen_generator(m); m.setup_optimizers(actor_lr=ACTOR_LR,critic_lr=CRITIC_LR,vae_lr=VAE_LR)
        m.load_state_dict(bstate,strict=True); load_opt_state(m,bopt); m.cost_critic_loss_cvae=MethodType(make_cost_update(agg),m)
        set_rng(brng); m.train(); refreeze(m); batch_rng=np.random.RandomState(SEED+101); traj=[]; stop=None
        for step in range(1,STEPS+1):
            ids=torch.as_tensor(batch_rng.choice(ds.n_transitions,size=BATCH,replace=True),dtype=torch.long)
            _,rs=m.critic_loss_vanilla(obs[ids],nobs[ids],act[ids],rew[ids],kap[ids],nkap[ids],done[ids])
            _,cs=m.cost_critic_loss_cvae(obs[ids],nobs[ids],act[ids],cost[ids],kap[ids],nkap[ids],done[ids])
            _,as_=m.actor_loss(obs[ids],kap[ids]); actor_grad=grad_l2(m.actor.parameters()); m.sync_weight()
            if step==1 or step%LOG_EVERY==0:
                d=audit(m,aobs,aact,akap)
                rec={'branch':name,'aggregation':agg,'step':step,'reward_q_target_mean':float(rs['loss/qr']),
                     'reward_critic_loss':float(rs['loss/critic_loss']),'cost_q_target_mean':float(cs['loss/qc']),
                     'cost_critic_loss':float(cs['loss/cost_critic_loss']),'cost_dual_loss':float(cs['loss/loss_qc_lag']),
                     'ood_fraction':float(cs['loss/ood_fraction']),'ood_count':int(cs['diag/ood_count']),
                     'ood_q_mean':cs['diag/ood_q_mean'],'ood_min_winner_fraction':cs['diag/min_winner_fraction'],
                     'cost_head_grad_l2':cs['diag/cost_head_grad_l2'],'cost_total_grad_l2':float(cs['diag/cost_grad_l2']),
                     'qc_lag_grad_l2':float(cs['diag/qc_lag_grad_l2']),'actor_loss':float(as_['loss/actor_loss']),
                     'actor_lag_loss':float(as_['loss/loss_actor_lag']),'actor_grad_l2':float(actor_grad),**d}
                vals=[rec['reward_q_target_mean'],rec['reward_critic_loss'],rec['cost_q_target_mean'],rec['cost_critic_loss'],rec['actor_loss'],rec['actor_grad_l2'],rec['cost_total_grad_l2']]
                if not all(math.isfinite(x) for x in vals): stop={'step':step,'reason':'non-finite diagnostic'}
                if stop is None and (abs(rec['reward_q_target_mean'])>100 or rec['reward_critic_loss']>100): stop={'step':step,'reason':'reward runaway guard'}
                if stop is None and (rec['actor_mean_abs']>0.95 or rec['actor_frac_abs_gt_0p99']>0.90): stop={'step':step,'reason':'actor saturation guard'}
                if stop is None and rec['cost_q_target_mean']<1e-12 and all(x<-20 for x in rec['cost_behavior_raw_head_means']): stop={'step':step,'reason':'dead-softplus cost critic guard'}
                traj.append(rec)
                with LOG.open('a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
                print(f"{step:6d} Qr={rec['reward_q_target_mean']:+.5g} Qloss={rec['reward_critic_loss']:.4g} Qc={rec['cost_q_target_mean']:.3e} |a|={rec['actor_mean_abs']:.4f} sat={rec['actor_frac_abs_gt_0p99']:.3f} OOD={rec['ood_fraction']:.3f} headgrad={[round(x,3) for x in rec['cost_head_grad_l2']]}")
                if stop is not None: print('STOP:',stop); break
        report['branches'][name]={'aggregation':agg,'completed_steps':traj[-1]['step'] if traj else 0,'stop':stop,'trajectory':traj,'last':traj[-1] if traj else None}
    report['elapsed_seconds']=time.time()-t0
    c=report['branches']['min_ood_control']; t=report['branches']['mean_ood_treatment']
    if c['stop'] is not None and t['stop'] is None: verdict='MEAN_OOD_QUALIFIED_STABILITY_PASS'
    elif c['stop'] is not None and t['stop'] is not None: verdict='BOTH_UNSTABLE'
    elif c['stop'] is None and t['stop'] is not None: verdict='MEAN_OOD_REJECTED_CONTROL_STABLER'
    else: verdict='BOTH_SURVIVED_REQUIRES_METRIC_COMPARISON'
    report['paired_verdict']=verdict; REPORT.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print('\n'+'='*88); print('PAIRED VERDICT:',verdict); print('='*88)
    for name,_ in BRANCHES:
        b=report['branches'][name]; print(name,'completed=',b['completed_steps'],'stop=',b['stop'])
        if b['last']:
            z=b['last']; print('  final Qr=',z['reward_q_target_mean'],'Qc=',z['cost_q_target_mean'],'|a|=',z['actor_mean_abs'],'OOD=',z['ood_fraction']); print('  head grads=',z['cost_head_grad_l2']); print('  behavior raw means=',z['cost_behavior_raw_head_means'])
    print('REPORT:',REPORT); print('REPORT SHA256:',sha256(REPORT)); print('LOG:',LOG); print('LOG SHA256:',sha256(LOG)); print('V3-E PILOT COMPLETE')

if __name__=='__main__': main()
