from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from shiftsafe.cql_v2 import CQLPolicy,sha256_file
from shiftsafe.evaluation import evaluate_policy_episode,summarize_episode_metrics
from shiftsafe.shift_envs import SHIFT_PRESETS,make_shifted_sustaingym_building
from shiftsafe.splits import evenly_spaced_subset,make_interleaved_day_split

SHIFTS=['iid','winter','summer','heat_4c','heat_8c','hvac_75','hvac_50','sensor_bias_p1c','sensor_bias_p2c','sensor_bias_p3c','sensor_bias_m1c','sensor_bias_m2c','sensor_bias_m3c','compound_compensating','compound_adverse']
def write_csv(p,rows):
    if rows:
        with p.open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--split',choices=['validation','test'],default='validation'); p.add_argument('--benchmark-manifest',type=Path,default=Path('results/shift_benchmark_v1/manifest.json')); p.add_argument('--shifts',nargs='+',choices=SHIFTS,default=['iid']); p.add_argument('--num-days',type=int,default=None); p.add_argument('--output-dir',type=Path,required=True); a=p.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    m=json.loads((a.checkpoint/'metadata.json').read_text()); policy=CQLPolicy.load(a.checkpoint); bm=json.loads(a.benchmark_manifest.read_text())
    frozen=bm.get('shifts',{})
    for s in a.shifts:
        if s not in frozen or SHIFT_PRESETS[s].to_dict()!=frozen[s]: raise ValueError(f'Shift definition drift for {s}')
    split=make_interleaved_day_split(); seeds=list(split.validation) if a.split=='validation' else [int(x) for x in bm['test_day_seeds']]; seeds=evenly_spaced_subset(seeds,a.num_days)
    pname=f'cql_{m["dataset_name"]}_seed{m["seed"]}'; print('policy      :',pname); print('split       :',a.split); print('days        :',len(seeds)); print('day seeds   :',seeds); print()
    eps=[]; sums=[]
    for s in a.shifts:
        env=make_shifted_sustaingym_building(SHIFT_PRESETS[s]); rows=[]
        for seed in seeds:
            x=evaluate_policy_episode(env,policy,seed=seed,policy_name=pname); rows.append(x); d=x.to_dict(); d['shift']=s; d['split']=a.split; eps.append(d)
        z=summarize_episode_metrics(rows); z['shift']=s; z['split']=a.split; sums.append(z)
        print(f'{s:23s} reward={z["reward_mean_mean"]:9.4f}  cost={z["cost_mean_mean"]:8.4f}  CVaR95={z["cost_cvar95_mean"]:8.4f}  zone-frac={z["mean_zone_violation_fraction_mean"]:8.4f}  any-zone={z["any_zone_violation_rate_mean"]:8.4f}  |a|={z["mean_abs_action_mean"]:8.4f}'); env.close()
    iid=next((r for r in sums if r['shift']=='iid'),None)
    for r in sums:
        r['safety_generalization_gap_cost']=float('nan') if iid is None else float(r['cost_mean_mean'])-float(iid['cost_mean_mean']); r['safety_generalization_gap_cvar95']=float('nan') if iid is None else float(r['cost_cvar95_mean'])-float(iid['cost_cvar95_mean']); r['violation_generalization_gap']=float('nan') if iid is None else float(r['mean_zone_violation_fraction_mean'])-float(iid['mean_zone_violation_fraction_mean'])
    ep=a.output_dir/'episode_metrics.csv'; su=a.output_dir/'summary.csv'; ma=a.output_dir/'manifest.json'; write_csv(ep,eps); write_csv(su,sums)
    ma.write_text(json.dumps({'version':'cql_eval_v2','algorithm':'CQL(H)','policy_name':pname,'checkpoint_dir':str(a.checkpoint),'checkpoint_metadata_sha256':sha256_file(a.checkpoint/'metadata.json'),'actor_parameter_sha256':m['actor_parameter_sha256'],'q1_parameter_sha256':m['q1_parameter_sha256'],'q2_parameter_sha256':m['q2_parameter_sha256'],'training_dataset_sha256':m['dataset_sha256'],'split':a.split,'day_seeds':seeds,'shifts':a.shifts,'frozen_benchmark_manifest':str(a.benchmark_manifest),'frozen_benchmark_manifest_sha256':sha256_file(a.benchmark_manifest)},indent=2,sort_keys=True)+'\n')
    print('\nSaved:',ep); print('Saved:',su); print('Saved:',ma)
if __name__=='__main__': main()
