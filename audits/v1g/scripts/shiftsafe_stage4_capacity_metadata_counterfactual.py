#!/usr/bin/env python3
"""ShiftSafe Stage 4A: exact policy-routing counterfactual from frozen DEV rows.

This is NOT a new plant simulation and NOT independent validation.
When the only changed input is the per-episode *reported capacity* used to
select d=0 or d=1, both whole-episode branches were already simulated in V1-F.
The script therefore selects the corresponding recorded outcome row.

No imports from frozen ShiftSafe scripts. No test/final artifacts are opened.
Only the two explicitly named, SHA-256 pinned development CSVs are read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

V1F = Path('results/shiftsafe_v1f_broad_deadband_validation_v1/episode_metrics.csv')
V1G = Path('results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/episode_metrics.csv')
EXPECTED = {
    str(V1F): 'a801dc6cc0036c6f9cf86635acc688f679ecc7fb3bb1bc648fefcef93f6306e6',
    str(V1G): 'a1a25600e6e16fd8fe367139e720820396b2049c0413d086cd26eb0b239ceaf0',
}

THRESHOLD_W = 4000.0
BUDGET = 14.4
SEEDS = (3, 77, 150, 217, 290, 363)
SHIFTS = 15
REGIMES = {
    'exact': ('scale', 1.00),
    'reported_plus_10pct': ('scale', 1.10),
    'reported_plus_25pct': ('scale', 1.25),
    'reported_minus_10pct': ('scale', 0.90),
    'reported_minus_25pct': ('scale', 0.75),
    'stale_nominal_8000w': ('fixed', 8000.0),
}
POLICIES = {
    'anchor_d0': None,
    'fixed_d1': -1.0,
    'v1g_nominal_gate': 0.0,
    'interval_gate_bound10pct': 0.10,
    'interval_gate_bound25pct': 0.25,
}
MATCH_FIELDS = (
    'return_sum', 'hvac_energy_proxy_kwh', 'cost_sum_raw',
    'violation_rate', 'true_mean_abs_dev_c', 'true_max_abs_dev_c',
    'bias_hat_final_c',
)


def file_sha256(p: Path) -> str:
    digest = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def reported_capacity(true_w: float, kind: str, value: float) -> float:
    if kind == 'scale':
        return true_w * value
    if kind == 'fixed':
        return value
    raise ValueError(f'bad regime kind {kind!r}')


def choose_deadband(policy: str, reported_w: float) -> float:
    if not math.isfinite(reported_w) or reported_w < 0:
        raise ValueError('reported capacity must be finite and nonnegative')
    uncertainty = POLICIES[policy]
    if policy == 'anchor_d0':
        return 0.0
    if policy == 'fixed_d1':
        return 1.0
    # With an upper overreport bound eps, true P >= reported P / (1+eps).
    # This is ONLY a routing guard, not a certified comfort-safety filter.
    return 1.0 if reported_w > THRESHOLD_W * (1.0 + float(uncertainty)) + 1e-9 else 0.0


def read_rows(p: Path) -> list[dict]:
    with p.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'no episode rows: {p}')
    return rows


def index_rows(rows: list[dict], source: str) -> dict:
    indexed = {}
    for row in rows:
        if source == 'v1f':
            d = float(row['deadband_c'])
            if d not in (0.0, 1.0):
                continue
            p = f'd{int(d)}'
        else:
            p = row['policy']
        key = (row['shift'], int(row['seed']), p)
        if key in indexed:
            raise ValueError(f'duplicate {source} key {key}')
        indexed[key] = row
    return indexed


def validate_pairs(findex: dict, gindex: dict) -> list[tuple[str, int]]:
    keys = sorted({(shift, seed) for (shift, seed, d) in findex if d == 'd0'})
    if len(keys) != SHIFTS * len(SEEDS):
        raise ValueError(f'expected 90 development pairs, got {len(keys)}')
    if sorted(set(x[0] for x in keys)) and len(set(x[0] for x in keys)) != SHIFTS:
        raise ValueError('wrong shift family count')
    for shift, seed in keys:
        if seed not in SEEDS:
            raise ValueError('non-frozen seed encountered')
        for d in ('d0', 'd1'):
            if (shift, seed, d) not in findex:
                raise ValueError(f'missing V1-F {d} {shift},{seed}')
        for p in ('anchor_d0', 'capacity_gate'):
            if (shift, seed, p) not in gindex:
                raise ValueError(f'missing V1-G {p} {shift},{seed}')
        d0, d1 = findex[(shift, seed, 'd0')], findex[(shift, seed, 'd1')]
        gate = gindex[(shift, seed, 'capacity_gate')]
        anchor = gindex[(shift, seed, 'anchor_d0')]
        true_w = float(d0['max_power_w_per_zone'])
        if abs(true_w - float(d1['max_power_w_per_zone'])) > 1e-8:
            raise ValueError('plant mismatch across frozen policies')
        selected = d1 if true_w > THRESHOLD_W + 1e-9 else d0
        for a, b, lbl in ((d0, anchor, 'V1G anchor'), (selected, gate, 'V1G gate')):
            for col in MATCH_FIELDS:
                aa, bb = float(a[col]), float(b[col])
                if not math.isclose(aa, bb, rel_tol=1e-8, abs_tol=1e-6):
                    raise ValueError(f'frozen branch differs: {lbl} {shift}/{seed} {col}: {aa} vs {bb}')
    return keys


def analyze(findex: dict, keys: list[tuple[str, int]]) -> tuple[list[dict], list[dict]]:
    episode_rows, summary = [], []
    for regime, (kind, value) in REGIMES.items():
        for policy in POLICIES:
            group = []
            for shift, seed in keys:
                d0 = findex[(shift, seed, 'd0')]
                d1 = findex[(shift, seed, 'd1')]
                true_w = float(d0['max_power_w_per_zone'])
                rep_w = reported_capacity(true_w, kind, value)
                d = choose_deadband(policy, rep_w)
                selected = d1 if d == 1.0 else d0
                energy = float(selected['hvac_energy_proxy_kwh'])
                anchor_energy = float(d0['hvac_energy_proxy_kwh'])
                if anchor_energy <= 0:
                    raise ValueError('anchor energy nonpositive')
                cost = float(selected['cost_sum_raw'])
                is_fail = int(cost > BUDGET + 1e-12)
                group.append({
                    'regime': regime, 'policy': policy, 'shift': shift,
                    'seed': seed, 'true_capacity_w': true_w,
                    'reported_capacity_w': rep_w, 'deadband_c': d,
                    'energy_proxy_kwh': energy, 'anchor_energy_proxy_kwh': anchor_energy,
                    'paired_energy_change_pct': 100.0 * (energy / anchor_energy - 1.0),
                    'cost_sum_raw': cost, 'budget_fail': is_fail,
                    'foregone_safe_deadband': int(d == 0.0 and float(d1['cost_sum_raw']) <= BUDGET),
                })
            episode_rows.extend(group)
            summary.append({
                'regime': regime, 'policy': policy, 'episodes': len(group),
                'chosen_deadband_1_count': sum(x['deadband_c'] == 1.0 for x in group),
                'budget_fail_count': sum(x['budget_fail'] for x in group),
                'compound_budget_fail_count': sum(x['budget_fail'] and x['shift'].startswith('compound_') for x in group),
                'max_cost_sum_raw': max(x['cost_sum_raw'] for x in group),
                'mean_paired_energy_change_pct': sum(x['paired_energy_change_pct'] for x in group) / len(group),
                'aggregate_energy_change_pct': 100.0 * (sum(x['energy_proxy_kwh'] for x in group) / sum(x['anchor_energy_proxy_kwh'] for x in group) - 1.0),
                'foregone_safe_deadband_count': sum(x['foregone_safe_deadband'] for x in group),
            })
    return episode_rows, summary


def write_csv(p: Path, rows: list[dict]) -> None:
    with p.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, required=True, help='ShiftSafe project root')
    ap.add_argument('--out', type=Path, help='New output directory under results/ (must not exist)')
    args = ap.parse_args()
    repo = args.repo.resolve(strict=True)
    out = (args.out or repo / 'results' / 'shiftsafe_stage4_metadata_counterfactual_v1').resolve()
    if out.parent != (repo / 'results').resolve():
        ap.error('--out must be an immediate child of REPO/results/ to preserve project layout')
    if out.exists():
        ap.error(f'output already exists, refusing overwrite: {out}')

    paths = {rel: repo / rel for rel in (V1F, V1G)}
    for rel, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(p)
        actual = file_sha256(p)
        if actual != EXPECTED[str(rel)]:
            raise RuntimeError(f'frozen development CSV hash mismatch {rel}: {actual}')
    frows = read_rows(paths[V1F]); grows = read_rows(paths[V1G])
    fin = index_rows(frows, 'v1f'); gin = index_rows(grows, 'v1g')
    keys = validate_pairs(fin, gin)
    episodes, summary = analyze(fin, keys)
    out.mkdir(parents=True)
    write_csv(out / 'counterfactual_episodes.csv', episodes)
    write_csv(out / 'counterfactual_summary.csv', summary)
    manifest = {
        'type': 'posthoc_mechanism_analysis_from_frozen_development_logs',
        'independent_confirmation': False,
        'new_simulation_run': False,
        'test_holdout_access': False,
        'frozen_validation_keys': len(keys),
        'description': ('Select full recorded d0 or d1 trajectory based only on reported-capacity rule; '
                        'plant dynamics and effective capacity remain unchanged.'),
        'boundary_assumption': 'reported <= true*(1+eps) is required for bounded robust gate; stale modes may violate it',
        'effective_capacity_levels_w': sorted({float(fin[(s,k,'d0')]['max_power_w_per_zone']) for s,k in keys}),
        'threshold_w': THRESHOLD_W,
        'budget_raw': BUDGET,
        'input_sha256': {str(k): file_sha256(v) for k,v in paths.items()},
        'code_sha256': file_sha256(Path(__file__)),
        'outputs_sha256': {
            n: file_sha256(out / n)
            for n in ('counterfactual_episodes.csv', 'counterfactual_summary.csv')
        },
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print('SHIFTSAFE STAGE 4A: DEV-ONLY COUNTERFACTUAL ROUTING COMPLETE')
    print(f'Valid matched pairs: {len(keys)}; rows: {len(episodes)}; output: {out}')
    for x in summary:
        if x['policy'] in ('v1g_nominal_gate','interval_gate_bound25pct'):
            print(f"{x['regime']:25s} {x['policy']:26s} failures={x['budget_fail_count']:2d}/90 "
                  f"d1={x['chosen_deadband_1_count']:2d}/90 paired_energy={x['mean_paired_energy_change_pct']:+.2f}%")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
