#!/usr/bin/env python3
"""Reproduce Stage-10 exploratory figures from *frozen development* Stage-5 CSVs.

No simulator execution, training, test/final data, or edits to frozen files.
Run from repository root:
  python -B research/manuscript/scripts/reproduce_stage10_figures.py --repo "$PWD"

Writes only research/manuscript/figures/SHIFTSAFE_STAGE10_*.png/.svg.
Existing figures are not overwritten unless --overwrite is explicitly set.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REL = Path('results/shiftsafe_stage5_capacity_boundary_full_v1')
EXPECTED_SHA = {
    'physical_episodes.csv': 'a45287f1ac3f17f6372e561c67b8b091901876dd5d651dfd8ab319e7c38be23d',
    'policy_outcomes.csv': 'f35319deff2e6dbb61d72e501ac024ca79a6272dff6ead65c38c14291e9855dc',
    'summary.csv': 'c253a3202ac6db7a426a7f302e8e07f8d2f4138cb690758a0cc9d0a25c8e523d',
}

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_inputs(base: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    for filename, expected in EXPECTED_SHA.items():
        actual = sha256(base / filename)
        if actual != expected:
            raise RuntimeError(f'SHA mismatch: {base / filename}: {actual} != {expected}')
    phys = pd.read_csv(base / 'physical_episodes.csv')
    routed = pd.read_csv(base / 'policy_outcomes.csv')
    if len(phys) != 84 or len(routed) != 672:
        raise RuntimeError('Unexpected row count (physical 84; routed 672 required)')
    summary = routed.groupby(['report_mode','policy']).agg(n=('budget_failure','size'),failures=('budget_failure','sum'))
    checks = {
        ('accurate','anchor_d0'):0, ('accurate','fixed_d1'):21,
        ('accurate','original_v1g_gate'):9, ('accurate','interval25_gate'):0,
        ('overreported_25pct','original_v1g_gate'):21,
        ('overreported_25pct','interval25_gate'):9,
        ('overreported_35pct','interval25_gate'):21,
        ('stale_8000w','interval25_gate'):21,
    }
    for key, expected in checks.items():
        v=summary.loc[key]
        if int(v['n'])!=42 or int(v['failures'])!=expected:
            raise RuntimeError(f'Unexpected group for {key}: {v.to_dict()}')
    return phys, routed

def save(fig, base: Path, filename: str, overwrite: bool) -> None:
    for ext in ['png','svg']:
        target = base / f'{filename}.{ext}'
        if target.exists() and not overwrite:
            raise FileExistsError(f'Output exists, use --overwrite explicitly: {target}')
        fig.savefig(target, dpi=200, bbox_inches='tight')
    plt.close(fig)

def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path, required=True)
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args()
    repo=args.repo.resolve()
    phys, routed = check_inputs(repo / REL)
    out = repo / 'research/manuscript/figures'
    out.mkdir(parents=True, exist_ok=True)
    # Figure 1: true capacity failure mechanism, from 84 *physical* runs only.
    raw=phys[phys['physical_policy']=='fixed_d1'].groupby('true_capacity_w_per_zone')['budget_failure'].agg(['sum','count']).sort_index()
    fig, ax=plt.subplots(figsize=(8,4.8))
    xx=range(len(raw)); bars=ax.bar(xx,raw['sum'])
    ax.set_xticks(list(xx), [f'{int(i):,}' for i in raw.index])
    ax.set_xlabel('True HVAC capacity (W per zone)')
    ax.set_ylabel('Cumulative comfort-budget failures (out of 6)')
    ax.set_ylim(0,6.75)
    ax.set_title('Fixed 1°C deadband: compound-shift development scenarios')
    ax.grid(axis='y', alpha=.2)
    for b,y in zip(bars, raw['sum']): ax.text(b.get_x()+b.get_width()/2,float(y)+.10,f'{int(y)}/6',ha='center',fontsize=9)
    save(fig,out,'SHIFTSAFE_STAGE10_FIG1_CAPACITY_FAILURES',args.overwrite)
    # Figure 2: exact 4x4 *routed* outcomes; paired duplicates are not independent.
    order_modes=['accurate','overreported_25pct','overreported_35pct','stale_8000w']
    modes=['Accurate','Overreported 25%','Overreported 35%','Stale at 8 kW']
    order_policies=['anchor_d0','fixed_d1','original_v1g_gate','interval25_gate']
    policy_labels=['Anchor 0°C','Fixed 1°C','V1-G 4 kW','Interval25 5 kW']
    df=routed.groupby(['report_mode','policy'])['budget_failure'].sum()
    fig,ax=plt.subplots(figsize=(9.3,5.2)); n=len(modes); m=len(order_policies); width=.19
    for j, (policy,label) in enumerate(zip(order_policies,policy_labels)):
        xs=[i+(j-1.5)*width for i in range(n)]; ys=[int(df.loc[(mode,policy)]) for mode in order_modes]
        ax.bar(xs,ys,width=width,label=label)
    ax.set_xticks(list(range(n)), modes)
    ax.set_ylim(0,25)
    ax.set_ylabel('Cumulative comfort-budget failures (out of 42)')
    ax.set_title('Stage 5: routed gate outcomes on shared physical trajectories')
    ax.legend(loc='upper left', ncol=2,fontsize=9)
    ax.grid(axis='y', alpha=.2)
    save(fig,out,'SHIFTSAFE_STAGE10_FIG2_METADATA_FAILURES',args.overwrite)
    print(json.dumps({'status':'PASS_STAGE10_FIGURES','source':str(REL),'physical_rollouts':84,'derived_outcomes':672,'figure_directory':str(out.relative_to(repo))},indent=2))
if __name__=='__main__': main()
