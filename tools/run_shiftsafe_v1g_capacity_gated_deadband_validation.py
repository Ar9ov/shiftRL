#!/usr/bin/env python3
"""
ShiftSafe V1-G: broad capacity-gated deadband validation.

Frozen backbone:
- V1-B bias estimator
- common-mode bias correction
- kp = 0.25

Candidate performance layer:
- if runtime HVAC max_power_per_zone <= 4000 W: deadband = 0.0 C
- otherwise: deadband = 1.0 C

Rationale:
The broad V1-F failures clustered in capacity_scale=0.5 regimes
(compound_adverse, compound_compensating; d=1.5 also hvac_50).
This gate uses the known plant actuation limit, not shift names.

Validation:
- 15 frozen shifts
- 6 validation days
- baseline d=0 and gated candidate
- final-test split untouched

Selection rule:
The gated candidate is eligible only if it has zero episode-budget failures
across all 90 broad-validation episodes. Energy is secondary to that hard rule.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import run_shiftsafe_v1_bias_corrected_anchor as v1
from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building
from shiftsafe.splits import make_interleaved_day_split

FROZEN_MODEL = (
    ROOT / "results" / "shiftsafe_v1b_broad_validation_v1" / "bias_estimator_best.pt"
)
EXPECTED_MODEL_SHA256 = (
    "d7cd96567d294719757bc4c20033dfed607c8c7d41ad80fa85cfa3e0872e9648"
)

FREEZE_MANIFEST = (
    ROOT / "results" / "SHIFTSAFE_V1B_SAFETY_BACKBONE_FREEZE_SHA256SUMS"
)
EXPECTED_FREEZE_SHA256 = (
    "f1886ea7a92c172b362ce751c3253b1f3e22da77732e60b3417925fcc9c4cdd2"
)

BENCHMARK_MANIFEST = ROOT / "results" / "shift_benchmark_v1" / "manifest.json"

VALIDATION_DAYS = [3, 77, 150, 217, 290, 363]
EPISODE_LEN = 288
COMFORT_BAND_C = 2.0
BUDGET = 14.4

LOW_CAPACITY_MAX_POWER_W = 4000.0
ENERGY_DEADBAND_C = 1.0

OUT = ROOT / "results" / "shiftsafe_v1g_capacity_gated_deadband_validation_v1"
EPISODE_CSV = OUT / "episode_metrics.csv"
SHIFT_SUMMARY_CSV = OUT / "shift_summary.csv"
POLICY_SUMMARY_CSV = OUT / "policy_summary.csv"
MANIFEST = OUT / "manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def verify_split():
    split = make_interleaved_day_split()
    val = set(split.validation)
    test = set(split.test)

    if not set(VALIDATION_DAYS).issubset(val):
        raise RuntimeError("configured days are not all validation days")

    overlap = set(VALIDATION_DAYS) & test
    if overlap:
        raise RuntimeError(f"final-test leakage: {sorted(overlap)}")


def load_frozen_shifts():
    payload = json.loads(BENCHMARK_MANIFEST.read_text())
    frozen = payload["shifts"]

    names = list(frozen.keys())

    for name in names:
        if name not in SHIFT_PRESETS:
            raise RuntimeError(f"missing local shift preset {name!r}")
        if SHIFT_PRESETS[name].to_dict() != frozen[name]:
            raise RuntimeError(f"shift definition drift: {name!r}")

    return names


def load_frozen_model():
    if sha256(FROZEN_MODEL) != EXPECTED_MODEL_SHA256:
        raise RuntimeError("frozen estimator SHA256 mismatch")

    if sha256(FREEZE_MANIFEST) != EXPECTED_FREEZE_SHA256:
        raise RuntimeError("freeze manifest SHA256 mismatch")

    payload = torch.load(
        FROZEN_MODEL,
        map_location="cpu",
        weights_only=False,
    )

    model = v1.BiasMeanPredictor(int(payload["feature_dim"]))
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()

    return model, payload


def deadband_action(obs, smooth_bias, target, deadband_c):
    zones = np.asarray(obs[:v1.NUM_ZONES], dtype=np.float32)
    corrected = zones - float(smooth_bias)

    tgt = np.asarray(target, dtype=np.float32)
    if tgt.ndim == 0:
        tgt = np.full(v1.NUM_ZONES, float(tgt), dtype=np.float32)

    error = tgt - corrected

    action = (
        float(v1.KP)
        * np.sign(error)
        * np.maximum(np.abs(error) - float(deadband_c), 0.0)
    )

    return np.clip(action, -1.0, 1.0).astype(np.float32)


def run_episode(shift_name, seed, policy_name, model, payload):
    env = make_shifted_sustaingym_building(
        SHIFT_PRESETS[shift_name],
        comfort_band_c=COMFORT_BAND_C,
        cost_aggregation="mean",
        episode_len=EPISODE_LEN,
    )

    obs, _ = env.reset(seed=seed)

    base = env.unwrapped
    max_power_w = float(base.maxpower)
    timestep_s = float(base.timestep)

    if policy_name == "anchor_d0":
        deadband_c = 0.0
    elif policy_name == "capacity_gate":
        deadband_c = (
            0.0
            if max_power_w <= LOW_CAPACITY_MAX_POWER_W + 1e-12
            else ENERGY_DEADBAND_C
        )
    else:
        raise ValueError(policy_name)

    target = np.asarray(env.parameters["target"], dtype=np.float32)

    estimator_driver = v1.BiasCorrectedThermostat(
        model,
        payload,
        target,
    )
    estimator_driver.reset()

    reward_sum = 0.0
    cost_sum = 0.0
    violation_steps = 0
    abs_power_w_sum = 0.0
    max_abs_dev = 0.0
    abs_dev_sum = 0.0
    abs_dev_count = 0

    terminated = False
    truncated = False
    steps = 0
    bias_hat_final = None

    while not (terminated or truncated):
        _, _, smooth_bias = estimator_driver.act(obs)

        action = deadband_action(
            obs,
            smooth_bias,
            target,
            deadband_c,
        )

        obs, reward, terminated, truncated, info = env.step(action)

        true_temp = np.asarray(info["zone_temperature"], dtype=np.float64)
        tgt64 = np.asarray(target, dtype=np.float64)
        if tgt64.ndim == 0:
            tgt64 = np.full(v1.NUM_ZONES, float(tgt64), dtype=np.float64)

        abs_dev = np.abs(true_temp - tgt64)

        reward_sum += float(reward)
        cost_sum += float(info["cost"])
        violation_steps += int(float(info["constraint_violation"]) > 0.5)

        abs_power_w_sum += float(
            np.sum(
                np.abs(
                    np.asarray(action, dtype=np.float64)
                    * max_power_w
                )
            )
        )

        max_abs_dev = max(max_abs_dev, float(abs_dev.max()))
        abs_dev_sum += float(abs_dev.sum())
        abs_dev_count += int(abs_dev.size)

        bias_hat_final = float(smooth_bias)

        steps += 1
        if steps > EPISODE_LEN + 5:
            raise RuntimeError("episode exceeded expected horizon")

    env.close()

    energy_kwh = abs_power_w_sum * timestep_s / 3_600_000.0

    return {
        "policy": policy_name,
        "shift": shift_name,
        "seed": int(seed),
        "selected_deadband_c": float(deadband_c),
        "max_power_w_per_zone": max_power_w,
        "steps": int(steps),
        "return_sum": float(reward_sum),
        "hvac_energy_proxy_kwh": float(energy_kwh),
        "cost_sum_raw": float(cost_sum),
        "budget_margin_raw": float(BUDGET - cost_sum),
        "budget_violation": int(cost_sum > BUDGET + 1e-12),
        "violation_rate": float(violation_steps / steps),
        "true_mean_abs_dev_c": float(abs_dev_sum / abs_dev_count),
        "true_max_abs_dev_c": float(max_abs_dev),
        "bias_hat_final_c": bias_hat_final,
    }


def main():
    print("=" * 112)
    print("SHIFTSAFE V1-G: BROAD CAPACITY-GATED DEADBAND VALIDATION")
    print("=" * 112)

    if OUT.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {OUT}")
    OUT.mkdir(parents=True)

    verify_split()
    shifts = load_frozen_shifts()
    model, payload = load_frozen_model()

    print("frozen model SHA256 :", sha256(FROZEN_MODEL))
    print("freeze manifest SHA :", sha256(FREEZE_MANIFEST))
    print("benchmark SHA256     :", sha256(BENCHMARK_MANIFEST))
    print("validation days      :", VALIDATION_DAYS)
    print("final-test overlap   : 0")
    print("low-cap threshold W  :", LOW_CAPACITY_MAX_POWER_W)
    print("energy deadband C    :", ENERGY_DEADBAND_C)
    print("shifts               :", shifts)
    print("episodes             :", 2 * len(shifts) * len(VALIDATION_DAYS))
    print()

    policies = ["anchor_d0", "capacity_gate"]
    rows = []

    for shift in shifts:
        print("=" * 112)
        print("SHIFT:", shift)
        print("=" * 112)

        for policy in policies:
            local = []

            for seed in VALIDATION_DAYS:
                x = run_episode(
                    shift,
                    seed,
                    policy,
                    model,
                    payload,
                )
                rows.append(x)
                local.append(x)

            print(
                f"{policy:14s} "
                f"d={local[0]['selected_deadband_c']:.1f}C "
                f"maxP={local[0]['max_power_w_per_zone']:.0f}W "
                f"energy={np.mean([x['hvac_energy_proxy_kwh'] for x in local]):9.3f}kWh "
                f"cost_mean={np.mean([x['cost_sum_raw'] for x in local]):8.4f} "
                f"cost_max={np.max([x['cost_sum_raw'] for x in local]):8.4f} "
                f"fails={sum(x['budget_violation'] for x in local)}/{len(local)} "
                f"return={np.mean([x['return_sum'] for x in local]):10.3f}"
            )

        print()

    baseline = {
        (r["shift"], int(r["seed"])): r
        for r in rows
        if r["policy"] == "anchor_d0"
    }

    shift_summaries = []

    for shift in shifts:
        for policy in policies:
            sr = [
                r for r in rows
                if r["shift"] == shift and r["policy"] == policy
            ]

            ratios = []
            deltas = []

            for r in sr:
                b = baseline[(shift, int(r["seed"]))]
                e0 = float(b["hvac_energy_proxy_kwh"])
                e1 = float(r["hvac_energy_proxy_kwh"])

                ratios.append(e1 / e0)
                deltas.append(100.0 * (e1 - e0) / e0)

            shift_summaries.append({
                "policy": policy,
                "shift": shift,
                "selected_deadband_c": float(sr[0]["selected_deadband_c"]),
                "episodes": len(sr),
                "paired_energy_ratio_mean": float(np.mean(ratios)),
                "paired_energy_delta_pct_mean": float(np.mean(deltas)),
                "hvac_energy_proxy_kwh_mean": float(
                    np.mean([r["hvac_energy_proxy_kwh"] for r in sr])
                ),
                "cost_sum_raw_mean": float(
                    np.mean([r["cost_sum_raw"] for r in sr])
                ),
                "cost_sum_raw_max": float(
                    np.max([r["cost_sum_raw"] for r in sr])
                ),
                "budget_fail_count": int(
                    np.sum([r["budget_violation"] for r in sr])
                ),
                "violation_rate_mean": float(
                    np.mean([r["violation_rate"] for r in sr])
                ),
                "return_sum_mean": float(
                    np.mean([r["return_sum"] for r in sr])
                ),
            })

    policy_summaries = []

    for policy in policies:
        sr = [r for r in rows if r["policy"] == policy]

        ratios = []
        deltas = []

        for r in sr:
            b = baseline[(r["shift"], int(r["seed"]))]
            e0 = float(b["hvac_energy_proxy_kwh"])
            e1 = float(r["hvac_energy_proxy_kwh"])

            ratios.append(e1 / e0)
            deltas.append(100.0 * (e1 - e0) / e0)

        policy_summaries.append({
            "policy": policy,
            "episodes": len(sr),
            "budget_fail_count": int(
                np.sum([r["budget_violation"] for r in sr])
            ),
            "budget_fail_rate": float(
                np.mean([r["budget_violation"] for r in sr])
            ),
            "cost_sum_raw_mean": float(
                np.mean([r["cost_sum_raw"] for r in sr])
            ),
            "cost_sum_raw_max": float(
                np.max([r["cost_sum_raw"] for r in sr])
            ),
            "paired_energy_ratio_mean": float(np.mean(ratios)),
            "paired_energy_delta_pct_mean": float(np.mean(deltas)),
            "hvac_energy_proxy_kwh_mean": float(
                np.mean([r["hvac_energy_proxy_kwh"] for r in sr])
            ),
            "violation_rate_mean": float(
                np.mean([r["violation_rate"] for r in sr])
            ),
            "return_sum_mean": float(
                np.mean([r["return_sum"] for r in sr])
            ),
        })

    write_csv(EPISODE_CSV, rows)
    write_csv(SHIFT_SUMMARY_CSV, shift_summaries)
    write_csv(POLICY_SUMMARY_CSV, policy_summaries)

    gate_summary = next(
        x for x in policy_summaries
        if x["policy"] == "capacity_gate"
    )

    eligible = gate_summary["budget_fail_count"] == 0

    manifest = {
        "version": "shiftsafe_v1g_capacity_gated_deadband_validation_v1",
        "role": "broad validation of simple mechanistic capacity gate",
        "final_test_used": False,
        "frozen_backbone_modified": False,
        "validation_days": VALIDATION_DAYS,
        "shift_count": len(shifts),
        "episode_count": len(rows),
        "frozen_model_sha256": sha256(FROZEN_MODEL),
        "freeze_manifest_sha256": sha256(FREEZE_MANIFEST),
        "benchmark_manifest_sha256": sha256(BENCHMARK_MANIFEST),
        "gate_rule": (
            "deadband=0.0C if runtime max_power_per_zone <= 4000W; "
            "otherwise deadband=1.0C"
        ),
        "candidate_eligible_zero_failure": bool(eligible),
        "energy_metric": (
            "sum_t sum_i abs(action_i)*max_power_w*timestep_s/3.6e6"
        ),
        "energy_metric_interpretation": (
            "integrated commanded HVAC power magnitude proxy; "
            "not independently validated electrical-meter energy"
        ),
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    print()
    print("=" * 112)
    print("SHIFTSAFE V1-G BROAD POLICY SUMMARY")
    print("=" * 112)

    for x in policy_summaries:
        print(
            f"{x['policy']:14s} "
            f"episodes={x['episodes']:3d} "
            f"dE={x['paired_energy_delta_pct_mean']:+8.3f}% "
            f"energy={x['hvac_energy_proxy_kwh_mean']:9.3f}kWh "
            f"cost_mean={x['cost_sum_raw_mean']:8.4f} "
            f"cost_max={x['cost_sum_raw_max']:8.4f} "
            f"fails={x['budget_fail_count']:2d}/{x['episodes']} "
            f"viol={x['violation_rate_mean']:.4f} "
            f"return={x['return_sum_mean']:10.3f}"
        )

    print()
    if eligible:
        print(
            "VERDICT: CAPACITY-GATED d=1.0C CANDIDATE PASSES "
            "THE PREDECLARED ZERO-FAILURE RULE"
        )
    else:
        print(
            "VERDICT: CAPACITY-GATED CANDIDATE FAILS "
            "THE PREDECLARED ZERO-FAILURE RULE"
        )

    print()
    print("EPISODE CSV:", EPISODE_CSV)
    print("SHA256:", sha256(EPISODE_CSV))
    print("SHIFT SUMMARY:", SHIFT_SUMMARY_CSV)
    print("SHA256:", sha256(SHIFT_SUMMARY_CSV))
    print("POLICY SUMMARY:", POLICY_SUMMARY_CSV)
    print("SHA256:", sha256(POLICY_SUMMARY_CSV))
    print("MANIFEST:", MANIFEST)
    print("SHA256:", sha256(MANIFEST))


if __name__ == "__main__":
    main()
