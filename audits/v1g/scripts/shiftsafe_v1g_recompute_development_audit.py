#!/usr/bin/env python3
"""Read-only, stdlib-only ShiftSafe V1-G episode CSV audit.

Usage (from project root):
  python -B audits/v1g/scripts/shiftsafe_v1g_recompute_development_audit.py \
      --repo "$PWD" --out audits/v1g/reports/v1g_episode_recomputation.md

No project code is imported or executed; final-test files are never accessed.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

G_CSV = Path('results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/episode_metrics.csv')
B_CSV = Path('results/shiftsafe_v1b_broad_validation_v1/episode_metrics.csv')
G_SUMMARY = Path('results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/policy_summary.csv')
SHIFTS_MANIFEST = Path('results/shift_benchmark_v1/manifest.json')
BUDGET=14.4

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def asf(r, col):
    return float(r[col])

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fmt(x,n=6):
    return f'{x:.{n}f}'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    repo=a.repo.resolve(strict=True)
    out=a.out if a.out.is_absolute() else repo/a.out
    if out.exists():
        raise SystemExit(f'Output already exists; refusing to overwrite: {out}')
    gp=repo/G_CSV;bp=repo/B_CSV;sp=repo/G_SUMMARY;mp=repo/SHIFTS_MANIFEST
    g=rows(gp);b=rows(bp);summary=rows(sp)
    want_shifts=set(json.loads(mp.read_text())['shifts'])
    if set(x['policy'] for x in g)!={'anchor_d0','capacity_gate'}:
        raise AssertionError('Unexpected policy names')
    gr={}
    for r in g:
        k=(r['policy'],r['shift'],int(r['seed']))
        if k in gr: raise AssertionError(f'Duplicate {k}')
        gr[k]=r
    pairkeys={(x['shift'],int(x['seed'])) for x in g}
    assert len(pairkeys)==90 and len(gr)==180, (len(pairkeys),len(gr))
    assert {s for s,_ in pairkeys}==want_shifts
    seeds={seed for _,seed in pairkeys}
    assert len(seeds)==6
    assert all((pol,s,seed) in gr for s,seed in pairkeys for pol in ('anchor_d0','capacity_gate'))
    bmap={(r['shift'],int(r['seed'])):r for r in b}
    assert len(bmap)==90 and set(bmap)==pairkeys
    br_cols=('return_sum','cost_sum_raw','budget_margin_raw','budget_violation','violation_rate','bias_hat_final_c')
    max_b_dif=max(abs(asf(gr[('anchor_d0',s,seed)],c)-asf(bmap[(s,seed)],c)) for s,seed in pairkeys for c in br_cols)
    assert max_b_dif <1e-8
    anchor=[gr[('anchor_d0',s,seed)] for s,seed in sorted(pairkeys)]
    gate=[gr[('capacity_gate',s,seed)] for s,seed in sorted(pairkeys)]
    pairs=list(zip(anchor,gate))
    assert all(asf(x,'hvac_energy_proxy_kwh')>0 for x in anchor)
    assert all(int(float(x['steps']))==288 for x in g)
    deltas=[100*(asf(y,'hvac_energy_proxy_kwh')/asf(x,'hvac_energy_proxy_kwh')-1) for x,y in pairs]
    means={
      'anchor_energy':mean(asf(x,'hvac_energy_proxy_kwh') for x in anchor),
      'gate_energy':mean(asf(x,'hvac_energy_proxy_kwh') for x in gate),
      'paired_delta_pct':mean(deltas),
      'aggregate_delta_pct':100*(sum(asf(y,'hvac_energy_proxy_kwh') for y in gate)/sum(asf(x,'hvac_energy_proxy_kwh') for x in anchor)-1),
      'anchor_cost':mean(asf(x,'cost_sum_raw') for x in anchor),
      'gate_cost':mean(asf(x,'cost_sum_raw') for x in gate),
      'max_cost':max(asf(x,'cost_sum_raw') for x in gate),
      'anchor_temp_mae':mean(asf(x,'true_mean_abs_dev_c') for x in anchor),
      'gate_temp_mae':mean(asf(x,'true_mean_abs_dev_c') for x in gate),
      'anchor_return':mean(asf(x,'return_sum') for x in anchor),
      'gate_return':mean(asf(x,'return_sum') for x in gate),
    }
    mr={x['policy']:x for x in summary}
    for pol in ('anchor_d0','capacity_gate'):
        expected=0.0 if pol=='anchor_d0' else means['paired_delta_pct']
        assert abs(float(mr[pol]['paired_energy_delta_pct_mean'])-expected)<1e-8
    assert abs(means['gate_energy']-float(mr['capacity_gate']['hvac_energy_proxy_kwh_mean']))<1e-8
    active=[(x,y) for x,y in pairs if asf(y,'selected_deadband_c')>0]
    inactive=[(x,y) for x,y in pairs if asf(y,'selected_deadband_c')==0]
    identical_cost=all(asf(x,'cost_sum_raw')==asf(y,'cost_sum_raw') for x,y in pairs)
    identical_viol=all(asf(x,'violation_rate')==asf(y,'violation_rate') for x,y in pairs)
    nonzero_cost=[y for _,y in pairs if asf(y,'cost_sum_raw')>0]
    active_cost_nonzero=[y for _,y in active if asf(y,'cost_sum_raw')>0]
    failing=sum(asf(x,'budget_violation')>0 for x in gate)
    shiftlines=[]
    for shift in sorted(want_shifts):
        pr=[(x,y) for x,y in pairs if x['shift']==shift]
        d=asf(pr[0][1],'selected_deadband_c')
        pmax=asf(pr[0][1],'max_power_w_per_zone')
        pct=mean(100*(asf(y,'hvac_energy_proxy_kwh')/asf(x,'hvac_energy_proxy_kwh')-1) for x,y in pr)
        mc=max(asf(y,'cost_sum_raw') for _,y in pr)
        shiftlines.append(f'| {shift} | {pmax:.0f} | {d:.1f} | {pct:+.5f}% | {mc:.6f} |')
    lines=[
      '# V1-G development-cohort episode-level recomputation',
      '',
      '> Recomputed exclusively from frozen development CSV files. This script does not inspect final-test artifacts or recompute step-level simulator costs/energies.',
      '',
      '## Source checksums',
      '',
      f'- `{G_CSV}`: `{sha256(gp)}`',
      f'- `{B_CSV}`: `{sha256(bp)}`',
      f'- `{G_SUMMARY}`: `{sha256(sp)}`',
      '',
      '## Completeness and pairing',
      '',
      f'- {len(g)} records = {len(anchor)} anchor + {len(gate)} gate; {len(pairkeys)} unique complete shift/seed pairs; {len(want_shifts)} shifts; {len(seeds)} seed IDs.',
      f'- Anchor matches earlier V1-B episode summary fields to maximum absolute numerical difference {max_b_dif:.3g}.',
      '',
      '## Findings',
      '',
      f'- Anchor energy proxy mean: **{means["anchor_energy"]:.9f} kWh-equivalent/episode**.',
      f'- Gate energy proxy mean: **{means["gate_energy"]:.9f} kWh-equivalent/episode**.',
      f'- Equal-weight mean paired percentage change: **{means["paired_delta_pct"]:+.9f}%**.',
      f'- Aggregate total-proxy percentage change: **{means["aggregate_delta_pct"]:+.9f}%**.',
      f'- Active deadband pairs: **{len(active)}**; inactive/reversion pairs: **{len(inactive)}**.',
      f'- Mean paired percentage change in active pairs: **{mean(100*(asf(y,"hvac_energy_proxy_kwh")/asf(x,"hvac_energy_proxy_kwh")-1) for x,y in active):+.9f}%**.',
      f'- Exact equality of episode-level comfort-cost totals across policies: **{identical_cost}**.',
      f'- Exact equality of episode-level violation rates: **{identical_viol}**.',
      f'- Budget exceedances: **{failing}/{len(gate)}** for gate.',
      f'- Nonzero comfort-cost gate episodes: **{len(nonzero_cost)}/{len(gate)}**; with active deadband: **{len(active_cost_nonzero)}/{len(active)}**.',
      f'- Max comfort cost: **{means["max_cost"]:.9f}** of budget {BUDGET} (**{100*means["max_cost"]/BUDGET:.4f}%**).',
      f'- Mean absolute true-temperature deviation: anchor **{means["anchor_temp_mae"]:.6f} °C**, gate **{means["gate_temp_mae"]:.6f} °C**.',
      f'- Mean return: anchor **{means["anchor_return"]:.6f}**, gate **{means["gate_return"]:.6f}**.',
      f'- Maximum observed true-temperature absolute deviation with active deadband: **{max(asf(y,"true_max_abs_dev_c") for _,y in active):.9f} °C**.',
      '',
      '## By shift (6 selected validation seeds each)',
      '',
      '| Shift | max power W/zone | deadband °C | mean paired energy delta | max comfort cost |',
      '|---|---:|---:|---:|---:|',
      *shiftlines,
      '',
      '## Limitations',
      '',
      '- No step-level actions, true temperature trajectories, raw `info["cost"]` traces, or current installed cost-wrapper source were provided. Physical/proxy-energy integration and comfort cost cannot be independently regenerated from first principles.',
      '- The development cohort was used in candidate design/selection. It is not an untouched confirmatory test.',
      '- Seven IID/single-common-bias scenarios share nominal operating settings and near-duplicate outcomes; 90 matched pairs do not represent 90 independent operating conditions.',
      '- No evidence of runtime budget monitoring or formal safe-set invariance comes from this CSV analysis.',
      ''
    ]
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text('\n'.join(lines),encoding='utf-8')
    print(f'WROTE {out}')

if __name__=='__main__':main()
