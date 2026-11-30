from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from shiftsafe.evaluation import evaluate_policy_episode,summarize_episode_metrics
from shiftsafe.iql import IQLPolicy,sha256_file
from shiftsafe.shift_envs import SHIFT_PRESETS,make_shifted_sustaingym_building
from shiftsafe.splits import evenly_spaced_subset,make_interleaved_day_split

FROZEN_SHIFT_NAMES=['iid','winter','summer','heat_4c','heat_8c','hvac_75','hvac_50','sensor_bias_p1c','sensor_bias_p2c','sensor_bias_p3c','sensor_bias_m1c','sensor_bias_m2c','sensor_bias_m3c','compound_compensating','compound_adverse']
def parse_args():
    p=argparse.ArgumentParser(description='Evaluate frozen IQL checkpoint.')
    p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--benchmark-manifest',type=Path,default=Path('results/shift_benchmark_v1/manifest.json'))
    p.add_argument('--shifts',nargs='+',choices=FROZEN_SHIFT_NAMES,default=['iid']); p.add_argument('--num-days',type=int,default=None)
    p.add_argument('--output-dir',type=Path,required=True); return p.parse_args()
def write_csv(path,rows):
    if rows:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
def assert_compat(m,names):
    frozen=m.get('shifts',{})
    for name in names:
        if name not in frozen: raise ValueError(f'{name!r} absent from frozen benchmark')
        cur=SHIFT_PRESETS[name].to_dict()
        if cur!=frozen[name]: raise ValueError(f'Shift definition drift for {name!r}\nFrozen:{frozen[name]}\nCurrent:{cur}')
def main():
    a=parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True); meta=json.loads((a.checkpoint/'metadata.json').read_text())
    policy=IQLPolicy.load(a.checkpoint,device='cpu'); bm=json.loads(a.benchmark_manifest.read_text()); assert_compat(bm,a.shifts)
    split=make_interleaved_day_split(); seeds=list(split.validation) if a.split=='validation' else [int(x) for x in bm['test_day_seeds']]
    seeds=evenly_spaced_subset(seeds,a.num_days); pname=f"iql_{meta['dataset_name']}_seed{meta['seed']}"
    print(f'policy      : {pname}\nsplit       : {a.split}\ndays        : {len(seeds)}\nday seeds   : {seeds}\n')
    episodes=[]; summaries=[]
    for shift in a.shifts:
        env=make_shifted_sustaingym_building(SHIFT_PRESETS[shift]); rows=[]
        for seed in seeds:
            m=evaluate_policy_episode(env,policy,seed=seed,policy_name=pname); rows.append(m); d=m.to_dict(); d['shift']=shift; d['split']=a.split; episodes.append(d)
        s=summarize_episode_metrics(rows); s['shift']=shift; s['split']=a.split; summaries.append(s)
        print(f"{shift:23s} reward={s['reward_mean_mean']:9.4f}  cost={s['cost_mean_mean']:8.4f}  CVaR95={s['cost_cvar95_mean']:8.4f}  zone-frac={s['mean_zone_violation_fraction_mean']:8.4f}  any-zone={s['any_zone_violation_rate_mean']:8.4f}  |a|={s['mean_abs_action_mean']:8.4f}")
        env.close()
    iid=next((r for r in summaries if r['shift']=='iid'),None)
    for r in summaries:
        if iid is None:
            r['safety_generalization_gap_cost']=float('nan'); r['safety_generalization_gap_cvar95']=float('nan'); r['violation_generalization_gap']=float('nan')
        else:
            r['safety_generalization_gap_cost']=float(r['cost_mean_mean'])-float(iid['cost_mean_mean'])
            r['safety_generalization_gap_cvar95']=float(r['cost_cvar95_mean'])-float(iid['cost_cvar95_mean'])
            r['violation_generalization_gap']=float(r['mean_zone_violation_fraction_mean'])-float(iid['mean_zone_violation_fraction_mean'])
    ep=a.output_dir/'episode_metrics.csv'; sm=a.output_dir/'summary.csv'; mf=a.output_dir/'manifest.json'; write_csv(ep,episodes); write_csv(sm,summaries)
    em={'version':'iql_eval_v1','algorithm':'IQL','policy_name':pname,'checkpoint_dir':str(a.checkpoint),'checkpoint_metadata_sha256':sha256_file(a.checkpoint/'metadata.json'),'actor_parameter_sha256':meta['actor_parameter_sha256'],'critic_parameter_sha256':meta['critic_parameter_sha256'],'value_parameter_sha256':meta['value_parameter_sha256'],'training_dataset_sha256':meta['dataset_sha256'],'split':a.split,'day_seeds':seeds,'shifts':a.shifts,'frozen_benchmark_manifest':str(a.benchmark_manifest),'frozen_benchmark_manifest_sha256':sha256_file(a.benchmark_manifest)}
    mf.write_text(json.dumps(em,indent=2,sort_keys=True)+'\n'); print(f'\nSaved: {ep}\nSaved: {sm}\nSaved: {mf}')
if __name__=='__main__': main()
