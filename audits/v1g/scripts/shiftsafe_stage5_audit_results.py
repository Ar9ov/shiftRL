#!/usr/bin/env python3
"""Independently audit Stage 5 artifacts using stdlib only. No simulator imports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

BASE = 'results/shiftsafe_stage5_capacity_boundary'
REPORT_MODES = ('accurate', 'overreported_25pct', 'overreported_35pct', 'stale_8000w')
POLICIES = ('anchor_d0', 'fixed_d1', 'original_v1g_gate', 'interval25_gate')
METRICS = ('steps', 'return_sum', 'cost_sum_raw', 'budget_failure', 'violation_rate',
           'max_true_abs_temp_deviation_c', 'action_weighted_effort_proxy_kwh')


def sha256(file):
    h = hashlib.sha256()
    with file.open('rb') as fd:
        for part in iter(lambda: fd.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def selected(policy, reported):
    if policy == 'anchor_d0':
        return 0.
    if policy == 'fixed_d1':
        return 1.
    if policy == 'original_v1g_gate':
        return float(reported > 4000.0 + 1e-9)
    if policy == 'interval25_gate':
        return float(reported > 5000.0 + 1e-9)
    raise ValueError(policy)


def run(repo: Path, phase: str):
    directory = repo / f'{BASE}_{phase}_v1'
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    physical = rows(directory / 'physical_episodes.csv')
    derived = rows(directory / 'policy_outcomes.csv')
    aggregate = rows(directory / 'summary.csv')
    errors = []
    nphysical = 4 if phase == 'smoke' else 84
    nrouted = nphysical // 2 * len(REPORT_MODES) * len(POLICIES)
    if len(physical) != nphysical or len(derived) != nrouted or len(aggregate) != 16:
        errors.append(f'wrong row counts: {len(physical)}, {len(derived)}, {len(aggregate)}')
    if (manifest['physical_rollout_count'], manifest['routed_counterfactual_rows']) != (nphysical, nrouted):
        errors.append('manifest row count mismatch')
    if manifest.get('phase') != phase or manifest.get('test_used') is not False:
        errors.append('bad manifest phase or test_used')
    for filename, digest in manifest['output_sha256'].items():
        if sha256(directory / filename) != digest:
            errors.append(f'SHA fail: {filename}')
    runner = repo / 'tools/run_shiftsafe_stage5_capacity_boundary.py'
    if not runner.is_file() or sha256(runner) != manifest['generator_sha256']:
        errors.append('runner changed since experiment')
    index = {}
    for p in physical:
        key = (p['shift'], p['seed'], p['true_capacity_w_per_zone'], p['physical_policy'])
        if key in index:
            errors.append('duplicate physical key')
        index[key] = p
        if int(p['steps']) != 288 or int(p['seed']) % 20 not in (3, 10, 17):
            errors.append('bad physical episode steps or day')
        if int(p['budget_failure']) != int(float(p['cost_sum_raw']) > 14.4 + 1e-12):
            errors.append('physical budget failure mismatch')
    observed = set()
    for r in derived:
        key = (r['shift'], r['seed'], r['true_capacity_w_per_zone'], r['report_mode'], r['policy'])
        if key in observed:
            errors.append('duplicate routed outcome')
        observed.add(key)
        report = float(r['reported_capacity_w_per_zone'])
        capacity = float(r['true_capacity_w_per_zone'])
        expected_report = {'accurate': capacity, 'overreported_25pct': 1.25 * capacity,
                           'overreported_35pct': 1.35 * capacity, 'stale_8000w': 8000.0}[r['report_mode']]
        if not math.isclose(report, expected_report, rel_tol=1e-12):
            errors.append('incorrect reported capacity')
        d = selected(r['policy'], report)
        physical_policy = 'anchor_d0' if d == 0. else 'fixed_d1'
        source = index.get((r['shift'], r['seed'], r['true_capacity_w_per_zone'], physical_policy))
        if source is None:
            errors.append('missing physical source for routed outcome')
            continue
        if r['trajectory_source'] != 'ROUTED_FROM_PHYSICAL_ANCHOR_OR_FIXED':
            errors.append('unexpected trajectory source labeling')
        if r['physical_policy'] != physical_policy or float(r['selected_deadband_c']) != d:
            errors.append('incorrect routing')
        for metric in METRICS:
            if r[metric] != source[metric]:
                errors.append(f'routed metric differs from physical source: {metric}')
        if int(r['budget_failure']) != int(float(r['cost_sum_raw']) > 14.4 + 1e-12):
            errors.append('routed budget failure mismatch')
    for row in aggregate:
        local = [r for r in derived if r['report_mode'] == row['report_mode'] and r['policy'] == row['policy']]
        if int(row['episodes']) != len(local):
            errors.append('summary episode count mismatch')
        if int(row['budget_fail_count']) != sum(int(r['budget_failure']) for r in local):
            errors.append('summary failure count mismatch')
        total = sum(float(r['action_weighted_effort_proxy_kwh']) for r in local)
        if not math.isclose(float(row['total_effort_proxy_kwh']), total, rel_tol=1e-12):
            errors.append('summary total effort mismatch')
    return {'status': 'PASS_CSV_AUDIT' if not errors else 'STOP',
            'phase': phase, 'physical_rollouts': len(physical),
            'derived_gate_records': len(derived), 'summary_rows': len(aggregate),
            'errors': sorted(set(errors))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--phase', choices=('smoke', 'full'), required=True)
    args = p.parse_args()
    res = run(args.repo.resolve(strict=True), args.phase)
    print(json.dumps(res, indent=2, sort_keys=True))
    if res['errors']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
