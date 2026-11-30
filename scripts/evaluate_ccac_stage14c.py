#!/usr/bin/env python3
"""Stage 14C ten-seed IID development comparison; NOT independent test evidence.
Requires trained Stage14C candidate, original V3-AE checkpoint, and BC checkpoints.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'src', ROOT / 'tools'):
    if str(_p) not in sys.path: sys.path.insert(0, str(_p))

from shiftsafe.bc import BCPolicy
from shiftsafe.policies import ThermostatPolicy
from shiftsafe_stage14c_input_hooks import InputStats, attach_input_hooks

RUNNER_SHA = 'a039654ae36b034e93e335ac6a5ca11a89987a802b7aabe4ed151ef832ed7419'
BUDGET = 14.4
EXPECTED_DATA = '4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for piece in iter(lambda:f.read(1024*1024),b''): h.update(piece)
    return h.hexdigest()

def import_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod; spec.loader.exec_module(mod)
    return mod

class StandardPolicy:
    def __init__(self, policy): self.policy=policy
    def reset(self): pass
    def act(self,obs): return self.policy.act(obs)
    def observe_cost(self,c): pass

class CCACPolicy:
    def __init__(self, model, cls): self.policy=cls(model)
    def reset(self): self.policy.reset()
    def act(self,obs): return self.policy.act_and_diagnostics(obs)[0]
    def observe_cost(self,c): self.policy.observe_cost(c)

class Thermo:
    def __init__(self, env):
        self.p=ThermostatPolicy(num_zones=env.num_zones,
              target_c=np.asarray(env.parameters['target'],dtype=np.float32), kp=0.25)
    def reset(self): pass
    def act(self,obs): return self.p.act(obs)
    def observe_cost(self,c): pass

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['obs_only','obs_kappa'],required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(3,13)))
    args=p.parse_args()
    if len(args.seeds)!=len(set(args.seeds)) or not args.seeds:
        raise SystemExit('Duplicate or empty seeds')
    output=ROOT/f'results/ccac_stage14c_{args.mode}_iid_v1'
    candidate=ROOT/f'results/ccac_stage14c_{args.mode}_v1'
    checkpoint=candidate/'candidate_model.pt'
    stats_file=candidate/'input_stats.npz'
    report=candidate/'candidate_report.json'
    original=ROOT/'tools/run_ccac_v3ae_anchored_integrated_candidate.py'
    if sha(original)!=RUNNER_SHA: raise SystemExit('Original runner has changed: STOP')
    data=ROOT/'data/offline_v1/high.npz'
    if sha(data)!=EXPECTED_DATA: raise SystemExit('Offline dataset hash mismatch: STOP')
    if output.exists(): raise SystemExit(f'Refuse overwrite: {output}')
    if not (checkpoint.is_file() and report.is_file() and stats_file.is_file()):
        raise SystemExit('Missing Stage14C candidate checkpoint/report/stats')
    rep=json.loads(report.read_text())
    if rep.get('stage14c_mode')!=args.mode: raise SystemExit('Report mode mismatch')
    if rep['phases']['joint']['stop'] is not None:
        raise SystemExit('Candidate stopped by stability guard; do NOT evaluate as accepted')
    if sha(stats_file)!=rep.get('stage14c_stats_sha256'):
        raise SystemExit('Normalizer checksum differs from report')
    # Import local, pinned original source modules without running training.
    import run_ccac_v3m_cost_lr_actor_pilot as v3m
    smoke=import_module(ROOT/'scripts/evaluate_ccac_v3ae_simulator_smoke.py',
                        'stage14c_orig_smoke')
    blend=import_module(ROOT/'scripts/evaluate_ccac_v3ae_delta_blend.py',
                        'stage14c_existing_eval_harness')
    original_model, ds, _ = smoke.load_candidate()
    model=v3m.build_model(ds)
    # This is a locally generated, user-owned checkpoint; never load unknown pickle files.
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if payload.get('stage14c_mode')!=args.mode or payload.get('stage14c_stats_sha256')!=rep['stage14c_stats_sha256']:
        raise SystemExit('Checkpoint normalizer provenance mismatch')
    model.load_state_dict(payload['model_state_dict'],strict=True)
    stats=InputStats.load(stats_file)
    hooks=attach_input_hooks(model,stats)
    model.eval()
    original_model.eval()
    old_policy=CCACPolicy(original_model,smoke.DeterministicRealtimeBudgetCCAC)
    new_policy=CCACPolicy(model,smoke.DeterministicRealtimeBudgetCCAC)
    norm_bc=BCPolicy.load(ROOT/'results/bc_input_scale_ablation_v1/norm',device='cpu')
    orig_bc=BCPolicy.load(ROOT/'results/bc_v1/high_seed0',device='cpu')
    policies=[('v3ae_raw_frozen',lambda env: old_policy),
              ('stage14c_'+args.mode,lambda env: new_policy),
              ('bc_original',lambda env: StandardPolicy(orig_bc)),
              ('bc_retrained_normalized',lambda env: StandardPolicy(norm_bc)),
              ('thermostat_kp_0p25',lambda env: Thermo(env))]
    output.mkdir(parents=True)
    rows=[]
    for name, factory in policies:
        for seed in args.seeds:
            env=blend.new_env()
            try:
                reward,cost,effort=blend.run_episode(env,factory(env),seed)
            finally:
                env.close()
            rows.append(dict(policy=name,seed=seed,return_sum=reward,cost_sum_raw=cost,
                             mean_abs_action=effort,budget_failure=int(cost>BUDGET+1e-12)))
            print(f'{name:26s} seed={seed:3d} reward={reward:9.1f} cost={cost:9.3f}',flush=True)
    with (output/'episode_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    by={name:[r for r in rows if r['policy']==name] for name,_ in policies}
    summary={}
    for name,rs in by.items():
        summary[name]={'mean_cost':float(np.mean([r['cost_sum_raw'] for r in rs])),
                       'max_cost':float(np.max([r['cost_sum_raw'] for r in rs])),
                       'passes':int(sum(not r['budget_failure'] for r in rs)),
                       'mean_return':float(np.mean([r['return_sum'] for r in rs]))}
    # More stringent than merely beating weak historical BC: safe on every matched seed
    # and higher mean return than BOTH normalized BC and thermostat.
    new=by['stage14c_'+args.mode]
    beats_bc=all(n['cost_sum_raw']<=b['cost_sum_raw']+1e-9 for n,b in zip(new,by['bc_retrained_normalized']))
    beats_thermo=all(n['cost_sum_raw']<=t['cost_sum_raw']+1e-9 for n,t in zip(new,by['thermostat_kp_0p25']))
    best_return=max(summary['bc_retrained_normalized']['mean_return'],summary['thermostat_kp_0p25']['mean_return'])
    accepted=beats_bc and beats_thermo and summary['stage14c_'+args.mode]['mean_return']>best_return
    result={'role':'development_only_not_holdout', 'mode':args.mode,'seeds':args.seeds,
            'budget':BUDGET,'normalizer_sha256':sha(stats_file),
            'candidate_sha256':sha(checkpoint),'summary':summary,
            'matched_cost_no_worse_than_norm_bc':beats_bc,
            'matched_cost_no_worse_than_thermostat':beats_thermo,
            'acceptance_rule':'No higher cost than normalized BC and thermostat on any matched seed AND higher mean return than both.',
            'status':'PASS_DEVELOPMENT_SCREEN' if accepted else 'REJECT_DEVELOPMENT_SCREEN'}
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
