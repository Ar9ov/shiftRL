#!/usr/bin/env python3
"""Stage14C preflight only: no training, rollouts, or checkpoint loading."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
for path in (ROOT/'src',ROOT/'tools'):
    if str(path) not in sys.path: sys.path.insert(0,str(path))
from shiftsafe_stage14c_input_hooks import InputStats,attach_input_hooks

EXPECTED={
 'tools/run_ccac_v3ae_anchored_integrated_candidate.py':'a039654ae36b034e93e335ac6a5ca11a89987a802b7aabe4ed151ef832ed7419',
 'tools/run_ccac_v3m_cost_lr_actor_pilot.py':'43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b',
 'tools/run_ccac_v3o_ongoing_bc_actor_pilot.py':'8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f',
 'tools/run_ccac_v3ad_boundary_calibrated_candidate.py':'a739b494800f2e9906a2942611ec86efd6ee938e3991778a51db94e8ce4ecd82',
 'references/shiftsafe_v1/CCAC/OSRL/osrl/algorithms/ccac.py':'f3e2a0b950cfa8ff2bc09ae7a6c8e78437c4824f30729f2c940a8910a88c29ac',
 'references/shiftsafe_v1/CCAC/OSRL/osrl/common/net.py':'8717d2ed2da339de6f9d52f0a628056c8192561d9daff90c28937cf566631c8b',
}
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def main():
    evidence=ROOT/'audits/rl_v3ae/evidence/SHIFTSAFE_STAGE14C_LOCAL_PREFLIGHT_v1.json'
    if evidence.exists(): raise SystemExit(f'Refuse overwrite: {evidence}')
    verified={}
    for name,expected in EXPECTED.items():
        path=ROOT/name
        if not path.is_file() or sha(path)!=expected:
            raise SystemExit(f'Source hash changed or missing: {name}')
        verified[name]=expected
    import run_ccac_v3m_cost_lr_actor_pilot as v3m
    fake=SimpleNamespace(observations=np.stack((np.zeros(10,dtype=np.float32),
                                               np.ones(10,dtype=np.float32)),axis=0))
    model=v3m.build_model(fake)
    model.eval()
    raw_obs=torch.ones(3,10,dtype=torch.float32)*22
    k=torch.tensor([[0.05],[0],[0.1]],dtype=torch.float32)
    actor_input=torch.cat((raw_obs,k),dim=1)
    q_input=torch.cat((actor_input,torch.zeros(3,6)),dim=1)
    with torch.no_grad():
        before=model.actor(actor_input,True,False)[0].clone()
        before_q=model.critic.predict(actor_input,torch.zeros(3,6))[0].clone()
    before_keys=set(model.state_dict())
    cv_hash=hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in model.cvae.parameters())).hexdigest()
    cl_hash=hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in model.classifier.parameters())).hexdigest()
    identity=InputStats('obs_only',np.zeros(10,dtype=np.float32),np.ones(10,dtype=np.float32))
    handles=attach_input_hooks(model,identity)
    with torch.no_grad():
        after=model.actor(actor_input,True,False)[0]
        after_q=model.critic.predict(actor_input,torch.zeros(3,6))[0]
    if not torch.allclose(before,after,atol=0,rtol=0):
        raise SystemExit('Identity hook changed actor output')
    if not torch.allclose(before_q,after_q,atol=0,rtol=0):
        raise SystemExit('Identity hook changed critic output')
    if set(model.state_dict())!=before_keys: raise SystemExit('state_dict keys changed')
    cv_after=hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in model.cvae.parameters())).hexdigest()
    cl_after=hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in model.classifier.parameters())).hexdigest()
    if cv_hash!=cv_after or cl_hash!=cl_after: raise SystemExit('Generator/classifier weights changed')
    for h in handles:h.remove()
    stats=InputStats('obs_kappa',np.full(10,20.,np.float32),np.full(10,2.,np.float32))
    handles=attach_input_hooks(model,stats)
    with torch.no_grad():
        new_act=model.actor(actor_input,True,False)[0]
        new_q=model.critic.predict(actor_input,torch.zeros(3,6))[0]
    if not (torch.isfinite(new_act).all() and torch.isfinite(new_q).all()):
        raise SystemExit('Scaled model output non-finite')
    if set(model.state_dict())!=before_keys: raise SystemExit('state_dict keys changed for scaled hook')
    evidence.parent.mkdir(parents=True,exist_ok=True)
    result={'status':'PASS_STAGE14C_READ_ONLY_ARCHITECTURE_PREFLIGHT',
            'training':'NOT RUN','simulation':'NOT RUN',
            'source_sha256':verified, 'hook_count':len(handles),
            'identity_actor_output_exact':True,'identity_critic_output_exact':True,
            'checkpoint_state_dict_keys_unchanged':True,
            'frozen_generator_classifier_parameters_untouched':True,
            'normalized_critic_actor_output_finite':True,
            'note':'Synthetic observation vectors only; no real dataset/model checkpoint loaded.'}
    evidence.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
