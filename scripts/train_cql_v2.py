from __future__ import annotations
import argparse
from pathlib import Path
from shiftsafe.datasets import load_dataset
from shiftsafe.cql_v2 import CQLConfig, extract_offline_arrays, train_cql, save_cql_checkpoint

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--dataset-name',required=True); p.add_argument('--seed',type=int,default=0); p.add_argument('--updates',type=int,default=None); p.add_argument('--log-every',type=int,default=1000); p.add_argument('--output-dir',type=Path,required=True); a=p.parse_args()
    ds=load_dataset(a.dataset); arr=extract_offline_arrays(ds); updates=len(arr['observations']) if a.updates is None else a.updates; cfg=CQLConfig()
    tr,mean,std,hist,arr=train_cql(ds,seed=a.seed,updates=updates,config=cfg,log_every=a.log_every,device='cpu')
    m=save_cql_checkpoint(a.output_dir,trainer=tr,obs_mean=mean,obs_std=std,history=hist,dataset_path=a.dataset,dataset_name=a.dataset_name,seed=a.seed,updates=updates,n_transitions=len(arr['observations']),config=cfg,obs_dim=arr['observations'].shape[1],action_dim=arr['actions'].shape[1])
    print(f'dataset                : {a.dataset}'); print(f'dataset name           : {a.dataset_name}'); print(f'seed                   : {a.seed}'); print(f'transitions            : {m["n_transitions"]}'); print(f'updates                : {m["updates"]}'); print(f'updates/transition     : {m["updates_per_transition"]:.6f}'); print(f'CQL weight             : {m["cql_weight"]}'); print(f'actor parameter sha256 : {m["actor_parameter_sha256"]}'); print(f'q1 parameter sha256    : {m["q1_parameter_sha256"]}'); print(f'q2 parameter sha256    : {m["q2_parameter_sha256"]}'); print(f'checkpoint             : {a.output_dir}')
if __name__=='__main__': main()
