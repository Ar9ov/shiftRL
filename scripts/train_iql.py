from __future__ import annotations
import argparse
from pathlib import Path
from shiftsafe.datasets import load_dataset
from shiftsafe.iql import IQLConfig, extract_offline_arrays, save_iql_checkpoint, train_iql

def parse_args():
    p=argparse.ArgumentParser(description='Train deterministic CPU IQL.')
    p.add_argument('--dataset',type=Path,required=True); p.add_argument('--dataset-name',required=True)
    p.add_argument('--seed',type=int,default=0); p.add_argument('--updates',type=int,default=None)
    p.add_argument('--log-every',type=int,default=1000); p.add_argument('--output-dir',type=Path,required=True)
    return p.parse_args()

def main():
    args=parse_args(); ds=load_dataset(args.dataset); arrays=extract_offline_arrays(ds)
    updates=len(arrays['observations']) if args.updates is None else args.updates; cfg=IQLConfig()
    trainer,prep,history,arrays=train_iql(ds,seed=args.seed,updates=updates,config=cfg,log_every=args.log_every,device='cpu')
    m=save_iql_checkpoint(args.output_dir,trainer=trainer,preprocessing=prep,history=history,
        dataset_path=args.dataset,dataset_name=args.dataset_name,seed=args.seed,updates=updates,
        n_transitions=len(arrays['observations']),config=cfg,obs_dim=arrays['observations'].shape[1],action_dim=arrays['actions'].shape[1])
    print(f"dataset                : {args.dataset}")
    print(f"dataset name           : {args.dataset_name}")
    print(f"seed                   : {args.seed}")
    print(f"transitions            : {m['n_transitions']}")
    print(f"updates                : {m['updates']}")
    print(f"updates/transition     : {m['updates_per_transition']:.6f}")
    print(f"reward scale           : {m['reward_scale']:.9g}")
    print(f"episode return range   : [{m['episode_return_min']:.6f}, {m['episode_return_max']:.6f}]")
    print(f"actor parameter sha256 : {m['actor_parameter_sha256']}")
    print(f"critic parameter sha256: {m['critic_parameter_sha256']}")
    print(f"value parameter sha256 : {m['value_parameter_sha256']}")
    print(f"checkpoint             : {args.output_dir}")
if __name__=='__main__': main()
