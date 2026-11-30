#!/usr/bin/env python3
"""NEW development-only validation of reported capacity miscalibration.

No frozen source or result file is modified. This is a new simulation run.
The only simulator input shift is the already-frozen SHIFT_PRESETS[shift].
Reported capacity is separate metadata used ONLY for policy selection.
The script never requests test/final day seeds.

Smoke: one new validation day; Full: six development-validation days.
These are new relative to V1-F/G, NOT independently confirmed unused by
all historical project experiments. This is DEVELOPMENT evidence only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EXPECTED_V1G_SHA = 'e78be2135502b1d8c1bf5ee5bcbd52e9f8709603d8a10dab5b474ac90683e138'
EXPECTED_ESTIMATOR_SHA = 'd7cd96567d294719757bc4c20033dfed607c8c7d41ad80fa85cfa3e0872e9648'
EXPECTED_FREEZE_MANIFEST_SHA = 'f1886ea7a92c172b362ce751c3253b1f3e22da77732e60b3417925fcc9c4cdd2'
NEW_DEV_SEEDS = (10, 30, 50, 70, 90, 110)
OLD_DEV_SEEDS = (3, 77, 150, 217, 290, 363)
SHIFTS = ('compound_adverse', 'compound_compensating', 'hvac_50', 'hvac_75')
REPORT_FACTORS = (('accurate', 1.0), ('overreported_25pct', 1.25))
POLICIES = ('anchor_d0', 'fixed_d1', 'original_v1g_gate', 'interval25_gate')
BUDGET = 14.4
THRESHOLD_W = 4000.0


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda: f.read(1024 * 1024), b''):
            h.update(x)
    return h.hexdigest()


def gate_action(policy, reported_capacity_w):
    if policy == 'anchor_d0':
        return 0.0
    if policy == 'fixed_d1':
        return 1.0
    if policy == 'original_v1g_gate':
        return float(reported_capacity_w > THRESHOLD_W + 1e-9)
    if policy == 'interval25_gate':
        return float(reported_capacity_w > 1.25 * THRESHOLD_W + 1e-9)
    raise ValueError(policy)


def one_episode(g, shift, seed, report_name, report_factor, policy, model, payload):
    env = g.make_shifted_sustaingym_building(
        g.SHIFT_PRESETS[shift],
        comfort_band_c=2.0,
        cost_aggregation='mean',
        episode_len=288,
    )
    try:
        obs, _ = env.reset(seed=seed)
        true_capacity_w = float(env.unwrapped.maxpower)
        reported_capacity_w = true_capacity_w * report_factor
        d = gate_action(policy, reported_capacity_w)
        target = np.asarray(env.parameters['target'], dtype=np.float32)
        estimator = g.v1.BiasCorrectedThermostat(model, payload, target)
        estimator.reset()
        nsteps = 0
        sumcost = 0.0
        sumreward = 0.0
        sumpower = 0.0
        violation_steps = 0
        max_abs_dev = 0.0
        terminated = truncated = False
        timestep = float(env.unwrapped.timestep)
        while not (terminated or truncated):
            _, _, smooth_bias = estimator.act(obs)
            action = g.deadband_action(obs, smooth_bias, target, d)
            obs, reward, terminated, truncated, info = env.step(action)
            costs = float(info['cost'])
            true_temp = np.asarray(info['zone_temperature'], dtype=np.float64)
            t64 = np.asarray(target, dtype=np.float64)
            if t64.ndim == 0:
                t64 = np.full_like(true_temp, float(t64))
            max_abs_dev = max(max_abs_dev, float(np.max(np.abs(true_temp - t64))))
            sumcost += costs
            sumreward += float(reward)
            violation_steps += int(float(info['constraint_violation']) > 0.5)
            sumpower += float(np.sum(np.abs(np.asarray(action, dtype=np.float64) * true_capacity_w)))
            nsteps += 1
            if nsteps > 288:
                raise RuntimeError('episode longer than 288 steps')
            if not all(math.isfinite(v) for v in (sumcost, sumreward, sumpower, max_abs_dev)):
                raise RuntimeError('nonfinite metric')
        if nsteps != 288:
            raise RuntimeError(f'unexpected episode length: {nsteps}')
        return {
            'shift': shift, 'seed': seed, 'report_mode': report_name,
            'policy': policy, 'true_capacity_w_per_zone': true_capacity_w,
            'reported_capacity_w_per_zone': reported_capacity_w,
            'deadband_c': d, 'steps': nsteps, 'return_sum': sumreward,
            'cost_sum_raw': sumcost, 'budget_failure': int(sumcost > BUDGET + 1e-12),
            'violation_rate': violation_steps / nsteps,
            'max_true_abs_temp_deviation_c': max_abs_dev,
            'action_weighted_effort_proxy_kwh': sumpower * timestep / 3_600_000.0,
        }
    finally:
        env.close()


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--phase', choices=('smoke', 'full'), required=True)
    args = p.parse_args()
    repo = args.repo.resolve(strict=True)
    out = repo / 'results' / f'shiftsafe_stage4b_capacity_metadata_{args.phase}_v1'
    if out.exists():
        p.error(f'refusing to overwrite: {out}')

    frozen = repo / 'tools' / 'run_shiftsafe_v1g_capacity_gated_deadband_validation.py'
    estimator_path = repo / 'results' / 'shiftsafe_v1b_broad_validation_v1' / 'bias_estimator_best.pt'
    freeze = repo / 'results' / 'SHIFTSAFE_V1B_SAFETY_BACKBONE_FREEZE_SHA256SUMS'
    for path, expected in ((frozen, EXPECTED_V1G_SHA), (estimator_path, EXPECTED_ESTIMATOR_SHA), (freeze, EXPECTED_FREEZE_MANIFEST_SHA)):
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f'FROZEN ARTIFACT MISSING/CHANGED: {path}')
    # Frozen module is imported only for a NEW explicitly invoked experiment.
    sys.path.insert(0, str(repo / 'tools'))
    sys.path.insert(0, str(repo / 'src'))
    import run_shiftsafe_v1g_capacity_gated_deadband_validation as g
    from shiftsafe.splits import make_interleaved_day_split

    split = make_interleaved_day_split()
    days = NEW_DEV_SEEDS[:1] if args.phase == 'smoke' else NEW_DEV_SEEDS
    if set(days) & set(OLD_DEV_SEEDS) or not set(days).issubset(set(split.validation)):
        raise RuntimeError('development seed reuse or test split leakage')
    if set(days) & set(split.test):
        raise RuntimeError('final/test day selected')
    loaded_shifts = g.load_frozen_shifts()
    if not set(SHIFTS).issubset(set(loaded_shifts)):
        raise RuntimeError('missing frozen shift preset')
    model, payload = g.load_frozen_model()

    rows = []
    for shift in SHIFTS:
        for seed in days:
            for name, factor in REPORT_FACTORS:
                for policy in POLICIES:
                    r = one_episode(g, shift, seed, name, factor, policy, model, payload)
                    rows.append(r)
                    print(f"{shift:24s} seed={seed:3d} {name:20s} {policy:20s} "
                          f"d={r['deadband_c']:.0f} cost={r['cost_sum_raw']:8.3f} "
                          f"effort={r['action_weighted_effort_proxy_kwh']:9.3f}", flush=True)

    # Derived summary is deliberately descriptive, not inferential.
    summary = []
    for name, _factor in REPORT_FACTORS:
        for policy in POLICIES:
            local = [r for r in rows if r['report_mode'] == name and r['policy'] == policy]
            summary.append({
                'report_mode': name, 'policy': policy, 'episodes': len(local),
                'budget_fail_count': sum(r['budget_failure'] for r in local),
                'max_cost_sum_raw': max(r['cost_sum_raw'] for r in local),
                'total_effort_proxy_kwh': sum(r['action_weighted_effort_proxy_kwh'] for r in local),
                'deadband_1_episode_count': sum(r['deadband_c'] == 1.0 for r in local),
            })

    out.mkdir(parents=True)
    write_csv(out / 'episode_metrics.csv', rows)
    write_csv(out / 'summary.csv', summary)
    meta = {
        'phase': args.phase, 'role': 'development only, new simulator evaluation',
        'test_used': False, 'new_relative_to_v1f_v1g_days': list(days),
        'broader_historical_seed_reuse': 'UNVERIFIED',
        'shifts': list(SHIFTS), 'report_modes': [x[0] for x in REPORT_FACTORS],
        'policies': list(POLICIES), 'budget': BUDGET,
        'no_frozen_source_modified': True,
        'method': 'external reported-capacity metadata separated from fixed simulator plant capacity',
        'frozen_sha256': {str(path.relative_to(repo)): sha256(path) for path in (frozen, estimator_path, freeze)},
        'new_runner_sha256': sha256(Path(__file__)),
        'outputs_sha256': {n: sha256(out / n) for n in ('episode_metrics.csv', 'summary.csv')},
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    (out / 'manifest.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    print(f'COMPLETED {len(rows)} NEW DEV EPISODES -> {out}')


if __name__ == '__main__':
    main()
