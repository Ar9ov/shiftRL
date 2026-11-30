#!/usr/bin/env python3
"""Stage 5: development-only capacity-boundary and metadata-error experiment.

Runs two *physical* action laws per capacity/shift/day: anchor (d=0 C) and
fixed deadband (d=1 C). Reconstructs nominal and interval-25 gating choices
from those trajectory results. Gate rows are deterministic routing
counterfactuals, NOT additional independent simulator rollouts.

DOES NOT touch final/test cases. DOES NOT modify any frozen artifacts.
The experiment is exploratory development evidence, NOT a confirmatory test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT_SRC_PATH = Path(__file__).resolve().parents[1] / 'audits' / 'v1g' / 'scripts'
sys.path.insert(0, str(ROOT_SRC_PATH))
from shiftsafe_stage5_preflight import STAGE5_DAYS, run as preflight_run  # noqa: E402

CAPACITY_W = (3900, 4000, 4100, 4800, 5000, 5200, 6000)
SHIFTS = ('compound_adverse', 'compound_compensating')
REPORT_MODES = ('accurate', 'overreported_25pct', 'overreported_35pct', 'stale_8000w')
POLICIES = ('anchor_d0', 'fixed_d1', 'original_v1g_gate', 'interval25_gate')
BUDGET = 14.4
LOW_CAP_W = 4000.0
EPISODE_LEN = 288
STAGE = 'stage5_capacity_boundary'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fd:
        for chunk in iter(lambda: fd.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def reported_capacity(true_capacity_w: float, report_mode: str) -> float:
    if report_mode == 'accurate':
        return float(true_capacity_w)
    if report_mode == 'overreported_25pct':
        return 1.25 * float(true_capacity_w)
    if report_mode == 'overreported_35pct':
        return 1.35 * float(true_capacity_w)
    if report_mode == 'stale_8000w':
        return 8000.0
    raise ValueError(f'Unknown report mode: {report_mode}')


def selected_deadband(policy: str, report_capacity_w: float) -> float:
    if policy == 'anchor_d0':
        return 0.0
    if policy == 'fixed_d1':
        return 1.0
    if policy == 'original_v1g_gate':
        return float(report_capacity_w > LOW_CAP_W + 1e-9)
    if policy == 'interval25_gate':
        return float(report_capacity_w > 1.25 * LOW_CAP_W + 1e-9)
    raise ValueError(f'Unknown policy: {policy}')


def source_policy(deadband_c: float) -> str:
    if deadband_c == 0.0:
        return 'anchor_d0'
    if deadband_c == 1.0:
        return 'fixed_d1'
    raise ValueError(f'Unexpected deadband: {deadband_c}')


def physical_episode(g, base_spec, shift_name, day, capacity_w, deadband, model, payload):
    # Preserve every aspect of the frozen compound shift EXCEPT true HVAC
    # capacity; do not write modifications into SHIFT_PRESETS or any source.
    spec = replace(base_spec, hvac_capacity_scale=float(capacity_w) / 8000.0,
                   name=f'{shift_name}_capacity_{int(capacity_w)}w')
    env = g.make_shifted_sustaingym_building(
        spec, comfort_band_c=2.0, cost_aggregation='mean', episode_len=EPISODE_LEN,
    )
    try:
        obs, _ = env.reset(seed=int(day))
        true_cap = float(env.unwrapped.maxpower)
        if not math.isclose(true_cap, float(capacity_w), rel_tol=1e-9, abs_tol=1e-6):
            raise RuntimeError(f'Unexpected plant maxpower {true_cap} for {capacity_w}')
        dt = float(env.unwrapped.timestep)
        target = np.asarray(env.parameters['target'], dtype=np.float32)
        estimator = g.v1.BiasCorrectedThermostat(model, payload, target)
        estimator.reset()
        reward_sum = 0.0
        cost_sum = 0.0
        abs_w_sum = 0.0
        viol_steps = 0
        steps = 0
        max_true_abs_dev = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            # Only observation and estimator outputs enter action selection.
            _, _, bias = estimator.act(obs)
            act = g.deadband_action(obs, bias, target, deadband)
            obs, reward, terminated, truncated, info = env.step(act)
            reward_sum += float(reward)
            cost_sum += float(info['cost'])
            viol_steps += int(float(info['constraint_violation']) > 0.5)
            abs_w_sum += float(np.sum(np.abs(np.asarray(act, dtype=np.float64) * true_cap)))
            temps = np.asarray(info['zone_temperature'], dtype=np.float64)
            target_f = np.asarray(target, dtype=np.float64)
            max_true_abs_dev = max(max_true_abs_dev, float(np.max(np.abs(temps - target_f))))
            steps += 1
            if steps > EPISODE_LEN:
                raise RuntimeError(f'Episode too long: {steps}')
            if not all(math.isfinite(x) for x in (reward_sum, cost_sum, abs_w_sum, max_true_abs_dev)):
                raise RuntimeError('Nonfinite simulator metric')
        if steps != EPISODE_LEN:
            raise RuntimeError(f'Expected {EPISODE_LEN} steps; got {steps}')
        if abs_w_sum <= 0:
            raise RuntimeError('Nonpositive commanded-HVAC effort proxy')
        return {
            'shift': shift_name,
            'seed': int(day),
            'true_capacity_w_per_zone': true_cap,
            'physical_policy': source_policy(float(deadband)),
            'deadband_c': float(deadband),
            'steps': steps,
            'return_sum': reward_sum,
            'cost_sum_raw': cost_sum,
            'budget_failure': int(cost_sum > BUDGET + 1e-12),
            'violation_rate': viol_steps / steps,
            'max_true_abs_temp_deviation_c': max_true_abs_dev,
            'action_weighted_effort_proxy_kwh': abs_w_sum * dt / 3_600_000.0,
        }
    finally:
        env.close()


def routed_outcomes(physical_rows):
    """Switch among observed physical-policy results, without resimulating."""
    physical_index = {
        (r['shift'], r['seed'], r['true_capacity_w_per_zone'], r['physical_policy']): r
        for r in physical_rows
    }
    if len(physical_index) != len(physical_rows):
        raise RuntimeError('Duplicate physical trajectory key')
    keys = sorted({key[:3] for key in physical_index})
    results = []
    for shift, seed, true_cap in keys:
        pair = physical_index[(shift, seed, true_cap, 'anchor_d0')], physical_index[(shift, seed, true_cap, 'fixed_d1')]
        for mode in REPORT_MODES:
            report_w = reported_capacity(true_cap, mode)
            for policy in POLICIES:
                d = selected_deadband(policy, report_w)
                base = physical_index[(shift, seed, true_cap, source_policy(d))]
                results.append({
                    'shift': shift, 'seed': seed, 'report_mode': mode,
                    'policy': policy,
                    'true_capacity_w_per_zone': true_cap,
                    'reported_capacity_w_per_zone': report_w,
                    'selected_deadband_c': d,
                    'trajectory_source': 'ROUTED_FROM_PHYSICAL_ANCHOR_OR_FIXED',
                    'physical_policy': source_policy(d),
                    'steps': base['steps'],
                    'return_sum': base['return_sum'],
                    'cost_sum_raw': base['cost_sum_raw'],
                    'budget_failure': base['budget_failure'],
                    'violation_rate': base['violation_rate'],
                    'max_true_abs_temp_deviation_c': base['max_true_abs_temp_deviation_c'],
                    'action_weighted_effort_proxy_kwh': base['action_weighted_effort_proxy_kwh'],
                })
        if pair[0]['steps'] != pair[1]['steps']:
            raise RuntimeError('Mismatched paired physical episode lengths')
    if len(results) != len(keys) * len(REPORT_MODES) * len(POLICIES):
        raise RuntimeError('Incorrect routed record count')
    return results


def summaries(rows):
    baseline = {(r['shift'], r['seed'], r['true_capacity_w_per_zone'], r['report_mode']): r
                for r in rows if r['policy'] == 'anchor_d0'}
    result = []
    for mode in REPORT_MODES:
        for policy in POLICIES:
            local = [r for r in rows if r['report_mode'] == mode and r['policy'] == policy]
            ratios = []
            anchor_total = 0.0
            for r in local:
                b = baseline[(r['shift'], r['seed'], r['true_capacity_w_per_zone'], r['report_mode'])]
                denominator = b['action_weighted_effort_proxy_kwh']
                if denominator <= 0:
                    raise RuntimeError('Invalid baseline denominator')
                ratios.append(100.0 * (1.0 - r['action_weighted_effort_proxy_kwh'] / denominator))
                anchor_total += denominator
            total = sum(r['action_weighted_effort_proxy_kwh'] for r in local)
            result.append({
                'report_mode': mode, 'policy': policy, 'episodes': len(local),
                'budget_fail_count': sum(int(r['budget_failure']) for r in local),
                'max_cost_sum_raw': max(r['cost_sum_raw'] for r in local),
                'total_effort_proxy_kwh': total,
                'anchor_total_effort_proxy_kwh': anchor_total,
                'aggregate_energy_proxy_saving_pct': 100.0 * (1 - total / anchor_total),
                'mean_paired_energy_proxy_saving_pct': float(np.mean(ratios)),
                'deadband_1_episode_count': sum(int(r['selected_deadband_c'] == 1.0) for r in local),
            })
    return result


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise RuntimeError('No rows to write')
    with path.open('w', newline='', encoding='utf-8') as fd:
        w = csv.DictWriter(fd, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--phase', choices=('smoke', 'full'), required=True)
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    target = repo / 'results' / f'shiftsafe_{STAGE}_{args.phase}_v1'
    if target.exists():
        parser.error(f'REFUSING TO OVERWRITE: {target}')
    precheck = preflight_run(repo)
    if precheck['errors']:
        print(json.dumps(precheck, indent=2), file=sys.stderr)
        raise SystemExit('STOP: Stage 5 preflight failed')

    # Verify every test day is in deterministic validation partition. No test
    # artifacts are opened; we only compute the day partition in memory.
    sys.path.insert(0, str(repo / 'tools'))
    sys.path.insert(0, str(repo / 'src'))
    import run_shiftsafe_v1g_capacity_gated_deadband_validation as g
    from shiftsafe.splits import make_interleaved_day_split

    day_partition = make_interleaved_day_split()
    days = STAGE5_DAYS[:1] if args.phase == 'smoke' else STAGE5_DAYS
    if set(days) - set(day_partition.validation) or set(days) & set(day_partition.test):
        raise RuntimeError('STOP: requested day outside development validation partition')
    g.load_frozen_shifts()  # verifies shift parameters against frozen benchmark manifest
    model, payload = g.load_frozen_model()  # verifies checkpoint and freeze hashes

    caps = CAPACITY_W[:2] if args.phase == 'smoke' else CAPACITY_W
    shift_names = SHIFTS[:1] if args.phase == 'smoke' else SHIFTS
    physical = []
    for shift in shift_names:
        spec = g.SHIFT_PRESETS[shift]
        for capacity in caps:
            for day in days:
                for d in (0.0, 1.0):
                    r = physical_episode(g, spec, shift, day, capacity, d, model, payload)
                    physical.append(r)
                    print(f'PHYSICAL shift={shift} trueW={capacity} day={day} d={d:.0f} '
                          f'cost={r["cost_sum_raw"]:.3f} proxy={r["action_weighted_effort_proxy_kwh"]:.3f} '
                          f'failure={r["budget_failure"]}', flush=True)
    outcomes = routed_outcomes(physical)
    summary = summaries(outcomes)
    # Artifact write only after all calculations complete. No files opened
    # from the final/test path and no frozen files modified.
    target.mkdir(parents=True, exist_ok=False)
    write_csv(target / 'physical_episodes.csv', physical)
    write_csv(target / 'policy_outcomes.csv', outcomes)
    write_csv(target / 'summary.csv', summary)
    checksums = {n: sha256(target / n) for n in ('physical_episodes.csv', 'policy_outcomes.csv', 'summary.csv')}
    metadata = {
        'phase': args.phase, 'development_only': True, 'test_used': False,
        'role': 'exploratory capacity-boundary diagnostic, not confirmation',
        'capacity_w': list(caps), 'shifts': list(shift_names), 'days': list(days),
        'report_modes': list(REPORT_MODES), 'policies': list(POLICIES),
        'budget': BUDGET,
        'cost_definition': 'sum of per-step mean-zone excess temperature beyond 2C comfort band',
        'energy_metric': 'sum(abs(normalized_action)*true_maxpower*dt)/3600000; commanded effort proxy, NOT metered electricity',
        'physical_rollout_count': len(physical), 'routed_counterfactual_rows': len(outcomes),
        'rollout_procedure': 'two physical action laws per shift, capacity, day; gate outcomes routed from those recorded traces',
        'independence_note': 'Gate rows/report modes/policies share physical trajectories; do not use as independent samples',
        'generalization_note': 'Development results only. Historical overlap beyond enumerated cohorts UNVERIFIED',
        'generator_sha256': sha256(Path(__file__)),
        'preflight_hashes': precheck['checked_hashes'],
        'output_sha256': checksums,
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    (target / 'manifest.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(f'COMPLETED {len(physical)} PHYSICAL ROLLOUTS, {len(outcomes)} ROUTED OUTCOMES: {target}', flush=True)
    for row in summary:
        print(f'{row["report_mode"]:20s} {row["policy"]:20s} '
              f'fail={row["budget_fail_count"]}/{row["episodes"]} '
              f'agg_saving={row["aggregate_energy_proxy_saving_pct"]:+.3f}%', flush=True)


if __name__ == '__main__':
    main()
