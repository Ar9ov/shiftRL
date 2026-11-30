#!/usr/bin/env python3
"""Read-only ShiftSafe Stage 3 historical comparison (standard library only).

Never executes project modules, touches checkpoints or accesses test/holdout paths.
Only reads two explicitly named development episode_metrics.csv files.
Prints a self-contained JSON analysis to stdout. Frozen project files are not changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

F_REL = 'results/shiftsafe_v1f_broad_deadband_validation_v1/episode_metrics.csv'
G_REL = 'results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/episode_metrics.csv'
BUDGET = 14.4
CONTINUOUS = ('return_sum', 'hvac_energy_proxy_kwh', 'cost_sum_raw',
              'violation_rate', 'true_mean_abs_dev_c', 'true_max_abs_dev_c',
              'bias_hat_final_c')


def load(path: Path):
    with path.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f'No rows: {path}')
    return rows


def mean(v):
    return sum(v) / len(v)


def num(row, col):
    return float(row[col])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', required=True, type=Path)
    args = p.parse_args()
    root = args.repo.resolve()
    fpath, gpath = root / F_REL, root / G_REL
    frows, grows = load(fpath), load(gpath)
    f = {}
    for r in frows:
        k = (float(r['deadband_c']), r['shift'], int(r['seed']))
        if k in f: raise RuntimeError(f'Duplicate V1-F key: {k}')
        f[k] = r
    g = {}
    for r in grows:
        k = (r['policy'], r['shift'], int(r['seed']))
        if k in g: raise RuntimeError(f'Duplicate V1-G key: {k}')
        g[k] = r
    keys = set((sh, sd) for d, sh, sd in f)
    assert len(f)==270 and len(g)==180 and len(keys)==90, 'unexpected historical cohort size'
    assert set(f) == {(d,s,k) for s,k in keys for d in (0.,1.,1.5)}, 'F incomplete'
    assert set(g) == {(p,s,k) for s,k in keys for p in ('anchor_d0','capacity_gate')}, 'G incomplete'

    match_count = 0
    low_n = active_n = 0
    exact = []
    for sh, sd in sorted(keys):
        anchor = f[(0.,sh,sd)]
        gate = g[('capacity_gate',sh,sd)]
        ganchor = g[('anchor_d0',sh,sd)]
        d = num(gate,'selected_deadband_c')
        if d not in (0.,1.): raise RuntimeError(f'unexpected gate d={d}')
        if num(gate,'max_power_w_per_zone') <= 4000 + 1e-12 and d != 0:
            raise RuntimeError(f'capacity rule failed for {sh} {sd}')
        if num(gate,'max_power_w_per_zone') > 4000 + 1e-12 and d != 1:
            raise RuntimeError(f'capacity rule failed for {sh} {sd}')
        low_n += d==0.
        active_n += d==1.
        for name, left, right in (
            ('anchor_equivalence',anchor,ganchor),
            ('gate_composition',f[(d,sh,sd)],gate)):
            for c in CONTINUOUS + ('budget_violation',):
                a,b = num(left,c),num(right,c)
                if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10):
                    raise RuntimeError(f'{name} mismatch {sh}/{sd}/{c}: {a} != {b}')
        match_count+=1

    def group(rows):
        E=[num(r,'hvac_energy_proxy_kwh') for r in rows]
        C=[num(r,'cost_sum_raw') for r in rows]
        return dict(episodes=len(rows),mean_energy_proxy_kwh=mean(E),sum_energy_proxy_kwh=sum(E),
                    mean_cumulative_cost=mean(C),max_cumulative_cost=max(C),
                    budget_failures=sum(c>BUDGET+1e-12 for c in C),
                    episodes_with_any_comfort_cost=sum(c>0 for c in C),
                    mean_violation_step_rate=mean([num(r,'violation_rate') for r in rows]),
                    mean_absolute_temperature_deviation_c=mean([num(r,'true_mean_abs_dev_c') for r in rows]))

    order=sorted(keys)
    baseline=[f[(0.,sh,sd)] for sh,sd in order]
    fixed=[f[(1.,sh,sd)] for sh,sd in order]
    fixed15=[f[(1.5,sh,sd)] for sh,sd in order]
    gated=[g[('capacity_gate',sh,sd)] for sh,sd in order]
    rows={'anchor_d0':baseline, 'fixed_d1':fixed, 'fixed_d1p5':fixed15, 'capacity_gate':gated}
    stats={k:group(v) for k,v in rows.items()}
    baseE=[num(r,'hvac_energy_proxy_kwh') for r in baseline]
    for k, rr in rows.items():
        ee=[num(r,'hvac_energy_proxy_kwh') for r in rr]
        stats[k]['mean_paired_energy_change_vs_anchor_pct']=mean([100*(a/b-1) for a,b in zip(ee,baseE)])
        stats[k]['aggregate_energy_change_vs_anchor_pct']=100*(sum(ee)/sum(baseE)-1)
    per_shift=[]
    for sh in sorted(set(sh for sh,sd in keys)):
        subset=[(sh,sd) for s,sd in order if s==sh]
        fa=[f[(1.,s,k)] for s,k in subset]; ga=[g[('capacity_gate',s,k)] for s,k in subset]
        b=[f[(0.,s,k)] for s,k in subset]
        per_shift.append(dict(shift=sh, max_power_w_per_zone=num(ga[0],'max_power_w_per_zone'),
             selected_deadband_c=num(ga[0],'selected_deadband_c'),
             fixed_1c_failures=sum(num(r,'budget_violation')>0.5 for r in fa),
             gated_failures=sum(num(r,'budget_violation')>0.5 for r in ga),
             fixed_1c_max_cost=max(num(r,'cost_sum_raw') for r in fa),
             gated_max_cost=max(num(r,'cost_sum_raw') for r in ga),
             fixed_1c_paired_energy_change_pct=mean([100*(num(a,'hvac_energy_proxy_kwh')/num(bb,'hvac_energy_proxy_kwh')-1) for a,bb in zip(fa,b)]),
             gated_paired_energy_change_pct=mean([100*(num(a,'hvac_energy_proxy_kwh')/num(bb,'hvac_energy_proxy_kwh')-1) for a,bb in zip(ga,b)])))
    low=[(sh,sd) for sh,sd in order if num(g[('capacity_gate',sh,sd)],'selected_deadband_c')==0.]
    safe_low=[(sh,sd) for sh,sd in low if num(f[(1.,sh,sd)],'budget_violation')==0]
    res={
      'scope':'historical development validation only; not independent confirmatory evidence',
      'inputs':{rel:hashlib.sha256((root/rel).read_bytes()).hexdigest() for rel in (F_REL,G_REL)},
      'matched_pairs':match_count, 'number_of_shift_families':len(per_shift),
      'gate_active_1c_episodes':active_n,'gate_anchor_0c_episodes':low_n,
      'gate_equals_F_fixed_or_anchor_every_recorded_metric':True,
      'statistics':stats,
      'low_capacity_episodes_where_fixed_1c_was_under_budget':len(safe_low),
      'fixed_1c_failures_among_low_capacity_episodes':sum(num(f[(1.,sh,sd)],'budget_violation')>0 for sh,sd in low),
      'additional_proxy_vs_fixed_1c_in_all_low_capacity_episodes_kwh':sum(num(g[('capacity_gate',sh,sd)],'hvac_energy_proxy_kwh')-num(f[(1.,sh,sd)],'hvac_energy_proxy_kwh') for sh,sd in low),
      'per_shift':per_shift,
      'warnings':[
        'The 4 kW/zone switch was chosen after seeing V1-F development failures; this is not an independent validation.',
        'Observed zero budget exceedances is not a formal safety guarantee.',
        'Energy is an action-weighted HVAC effort proxy, not metered electricity.',
        'Power threshold reads a configured environment parameter, not estimated unknown degradation.',
        'Comfort cost is mean zone degrees Celsius beyond 2 C band per step summed over 288 steps; not direct occupant experience.'
      ]
    }
    print(json.dumps(res,indent=2,sort_keys=True))

if __name__=='__main__':main()
