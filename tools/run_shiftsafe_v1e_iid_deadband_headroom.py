#!/usr/bin/env python3
"""
ShiftSafe V1-E: IID deadband energy-headroom pilot.

Frozen components:
- V1-B bias estimator
- common-mode bias correction
- kp = 0.25

Only the performance layer changes.

For corrected temperature error e = target - T_corrected:

    action = kp * sign(e) * max(|e| - deadband_c, 0)

deadband=0 exactly reproduces the frozen proportional anchor before clipping.

Purpose:
Determine whether exploiting the unused ±2 C safety band yields materially
larger commanded-HVAC energy savings than uniform gain attenuation.

This is a validation-only diagnostic. It does NOT use final-test days and
does NOT freeze a new controller.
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
    ROOT
    / "results"
    / "shiftsafe_v1b_broad_validation_v1"
    / "bias_estimator_best.pt"
)
EXPECTED_MODEL_SHA256 = (
    "d7cd96567d294719757bc4c20033dfed607c8c7d41ad80fa85cfa3e0872e9648"
)

FREEZE_MANIFEST = (
    ROOT
    / "results"
    / "SHIFTSAFE_V1B_SAFETY_BACKBONE_FREEZE_SHA256SUMS"
)
EXPECTED_FREEZE_SHA256 = (
    "f1886ea7a92c172b362ce751c3253b1f3e22da77732e60b3417925fcc9c4cdd2"
)

VALIDATION_DAYS = [3, 77, 150, 217, 290, 363]

# Diagnostic only: map the energy/safety frontier, not a final tuning sweep.
DEADBANDS_C = [0.0, 0.5, 1.0, 1.5, 1.75]

BUDGET = 14.4
COMFORT_BAND_C = 2.0
EPISODE_LEN = 288

OUT = ROOT / "results" / "shiftsafe_v1e_iid_deadband_headroom_v1"
EPISODE_CSV = OUT / "episode_metrics.csv"
SUMMARY_CSV = OUT / "deadband_summary.csv"
MANIFEST = OUT / "manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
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


def load_frozen_model():
    actual_model = sha256(FROZEN_MODEL)
    actual_freeze = sha256(FREEZE_MANIFEST)

    if actual_model != EXPECTED_MODEL_SHA256:
        raise RuntimeError(
            f"frozen model hash mismatch: {actual_model}"
        )

    if actual_freeze != EXPECTED_FREEZE_SHA256:
        raise RuntimeError(
            f"freeze manifest hash mismatch: {actual_freeze}"
        )

    payload = torch.load(
        FROZEN_MODEL,
        map_location="cpu",
        weights_only=False,
    )

    model = v1.BiasMeanPredictor(int(payload["feature_dim"]))
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()

    return model, payload


def deadband_action(
    obs: np.ndarray,
    smooth_bias: float,
    target: np.ndarray,
    deadband_c: float,
):
    zones = np.asarray(
        obs[:v1.NUM_ZONES],
        dtype=np.float32,
    )

    corrected = zones - float(smooth_bias)

    tgt = np.asarray(target, dtype=np.float32)
    if tgt.ndim == 0:
        tgt = np.full(
            v1.NUM_ZONES,
            float(tgt),
            dtype=np.float32,
        )

    error = tgt - corrected

    action = (
        float(v1.KP)
        * np.sign(error)
        * np.maximum(np.abs(error) - float(deadband_c), 0.0)
    )

    action = np.clip(action, -1.0, 1.0).astype(np.float32)

    return action, corrected, error


def run_episode(seed: int, deadband_c: float, model, payload):
    env = make_shifted_sustaingym_building(
        SHIFT_PRESETS["iid"],
        comfort_band_c=COMFORT_BAND_C,
        cost_aggregation="mean",
        episode_len=EPISODE_LEN,
    )

    obs, _ = env.reset(seed=seed)

    base = env.unwrapped

    max_power_w = float(base.maxpower)
    timestep_s = float(base.timestep)

    target = np.asarray(
        env.parameters["target"],
        dtype=np.float32,
    )

    bias_policy = v1.BiasCorrectedThermostat(
        model,
        payload,
        target,
    )
    bias_policy.reset()

    reward_sum = 0.0
    cost_sum = 0.0
    violation_steps = 0

    abs_power_w_sum = 0.0
    abs_action_sum = 0.0
    zero_zone_actions = 0
    total_zone_actions = 0

    true_abs_dev_sum = 0.0
    true_abs_dev_count = 0
    true_abs_dev_max = 0.0

    corrected_abs_dev_sum = 0.0
    corrected_abs_dev_count = 0

    bias_hat_final = None

    terminated = False
    truncated = False
    steps = 0

    while not (terminated or truncated):
        # Call frozen V1-B estimator logic solely to update its causal
        # bias-history state and retrieve the same smooth-bias estimate.
        _, _, smooth_bias = bias_policy.act(obs)

        action, corrected, _ = deadband_action(
            obs,
            smooth_bias,
            target,
            deadband_c,
        )

        obs, reward, terminated, truncated, info = env.step(action)

        true_temp = np.asarray(
            info["zone_temperature"],
            dtype=np.float64,
        )

        tgt64 = np.asarray(target, dtype=np.float64)
        if tgt64.ndim == 0:
            tgt64 = np.full(
                v1.NUM_ZONES,
                float(tgt64),
                dtype=np.float64,
            )

        true_abs_dev = np.abs(true_temp - tgt64)
        corr_abs_dev = np.abs(
            np.asarray(corrected, dtype=np.float64) - tgt64
        )

        reward_sum += float(reward)
        cost_sum += float(info["cost"])
        violation_steps += int(
            float(info["constraint_violation"]) > 0.5
        )

        action64 = np.asarray(action, dtype=np.float64)
        abs_power_w_sum += float(
            np.sum(np.abs(action64 * max_power_w))
        )
        abs_action_sum += float(
            np.sum(np.abs(action64))
        )

        zero_zone_actions += int(
            np.sum(np.abs(action64) <= 1e-12)
        )
        total_zone_actions += int(action64.size)

        true_abs_dev_sum += float(true_abs_dev.sum())
        true_abs_dev_count += int(true_abs_dev.size)
        true_abs_dev_max = max(
            true_abs_dev_max,
            float(true_abs_dev.max()),
        )

        corrected_abs_dev_sum += float(corr_abs_dev.sum())
        corrected_abs_dev_count += int(corr_abs_dev.size)

        bias_hat_final = float(smooth_bias)

        steps += 1
        if steps > EPISODE_LEN + 5:
            raise RuntimeError("episode exceeded expected horizon")

    env.close()

    energy_proxy_kwh = (
        abs_power_w_sum * timestep_s / 3_600_000.0
    )

    return {
        "deadband_c": float(deadband_c),
        "seed": int(seed),
        "steps": int(steps),
        "return_sum": float(reward_sum),
        "hvac_energy_proxy_kwh": float(energy_proxy_kwh),
        "cost_sum_raw": float(cost_sum),
        "budget_raw": BUDGET,
        "budget_margin_raw": float(BUDGET - cost_sum),
        "budget_violation": float(cost_sum > BUDGET + 1e-12),
        "violation_rate": float(violation_steps / steps),
        "true_mean_abs_dev_c": float(
            true_abs_dev_sum / true_abs_dev_count
        ),
        "true_max_abs_dev_c": float(true_abs_dev_max),
        "corrected_mean_abs_dev_c": float(
            corrected_abs_dev_sum / corrected_abs_dev_count
        ),
        "mean_abs_action_per_zone": float(
            abs_action_sum / total_zone_actions
        ),
        "zero_zone_action_fraction": float(
            zero_zone_actions / total_zone_actions
        ),
        "bias_hat_final_c": bias_hat_final,
    }


def main():
    print("=" * 106)
    print("SHIFTSAFE V1-E: IID DEADBAND ENERGY-HEADROOM PILOT")
    print("=" * 106)

    if OUT.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {OUT}")

    OUT.mkdir(parents=True)

    verify_split()
    model, payload = load_frozen_model()

    print("frozen model SHA256 :", sha256(FROZEN_MODEL))
    print("freeze manifest SHA :", sha256(FREEZE_MANIFEST))
    print("validation days     :", VALIDATION_DAYS)
    print("final-test overlap  : 0")
    print("deadbands C         :", DEADBANDS_C)
    print("episodes            :", len(VALIDATION_DAYS) * len(DEADBANDS_C))
    print()

    rows = []

    for d in DEADBANDS_C:
        print("-" * 106)
        print(f"DEADBAND={d:.2f} C")
        print("-" * 106)

        for seed in VALIDATION_DAYS:
            x = run_episode(seed, d, model, payload)
            rows.append(x)

            print(
                f"seed={seed:4d} "
                f"energy={x['hvac_energy_proxy_kwh']:9.3f}kWh "
                f"return={x['return_sum']:10.3f} "
                f"cost={x['cost_sum_raw']:8.4f} "
                f"{'PASS' if x['budget_violation'] == 0 else 'FAIL'} "
                f"viol={x['violation_rate']:.4f} "
                f"meanDev={x['true_mean_abs_dev_c']:.3f}C "
                f"maxDev={x['true_max_abs_dev_c']:.3f}C "
                f"zeroA={x['zero_zone_action_fraction']:.3f}"
            )

    baseline = {
        int(r["seed"]): r
        for r in rows
        if abs(float(r["deadband_c"])) < 1e-12
    }

    summaries = []

    for d in DEADBANDS_C:
        sr = [
            r for r in rows
            if abs(float(r["deadband_c"]) - d) < 1e-12
        ]

        energy = np.asarray(
            [r["hvac_energy_proxy_kwh"] for r in sr],
            dtype=np.float64,
        )
        ret = np.asarray(
            [r["return_sum"] for r in sr],
            dtype=np.float64,
        )
        cost = np.asarray(
            [r["cost_sum_raw"] for r in sr],
            dtype=np.float64,
        )
        fail = np.asarray(
            [r["budget_violation"] for r in sr],
            dtype=np.float64,
        )

        energy_delta_pct = []
        return_delta = []

        for r in sr:
            b = baseline[int(r["seed"])]

            eb = float(b["hvac_energy_proxy_kwh"])
            e = float(r["hvac_energy_proxy_kwh"])

            energy_delta_pct.append(
                100.0 * (e - eb) / eb
            )

            return_delta.append(
                float(r["return_sum"])
                - float(b["return_sum"])
            )

        summaries.append({
            "deadband_c": float(d),
            "episodes": len(sr),
            "hvac_energy_proxy_kwh_mean": float(energy.mean()),
            "hvac_energy_delta_pct_vs_anchor_mean": float(
                np.mean(energy_delta_pct)
            ),
            "return_sum_mean": float(ret.mean()),
            "return_delta_vs_anchor_mean": float(
                np.mean(return_delta)
            ),
            "cost_sum_raw_mean": float(cost.mean()),
            "cost_sum_raw_max": float(cost.max()),
            "budget_fail_rate": float(fail.mean()),
            "budget_pass_count": int(np.sum(fail == 0)),
            "violation_rate_mean": float(
                np.mean([r["violation_rate"] for r in sr])
            ),
            "true_mean_abs_dev_c_mean": float(
                np.mean([r["true_mean_abs_dev_c"] for r in sr])
            ),
            "true_max_abs_dev_c_max": float(
                np.max([r["true_max_abs_dev_c"] for r in sr])
            ),
            "zero_zone_action_fraction_mean": float(
                np.mean([r["zero_zone_action_fraction"] for r in sr])
            ),
        })

    write_csv(EPISODE_CSV, rows)
    write_csv(SUMMARY_CSV, summaries)

    MANIFEST.write_text(
        json.dumps(
            {
                "version": "shiftsafe_v1e_iid_deadband_headroom_v1",
                "role": (
                    "IID validation-only deadband energy-headroom diagnostic; "
                    "not a final controller-selection run"
                ),
                "final_test_used": False,
                "frozen_model_sha256": sha256(FROZEN_MODEL),
                "freeze_manifest_sha256": sha256(FREEZE_MANIFEST),
                "validation_days": VALIDATION_DAYS,
                "deadbands_c": DEADBANDS_C,
                "comfort_band_c": COMFORT_BAND_C,
                "episode_count": len(rows),
                "energy_metric": (
                    "sum_t sum_i abs(action_i)*max_power_w*timestep_s/3.6e6"
                ),
                "energy_metric_interpretation": (
                    "integrated commanded HVAC power magnitude proxy; "
                    "not independently validated electrical-meter energy"
                ),
                "policy_equation": (
                    "kp*sign(target-corrected_temp)*"
                    "max(abs(target-corrected_temp)-deadband_c,0)"
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    print()
    print("=" * 106)
    print("SHIFTSAFE V1-E IID DEADBAND SUMMARY")
    print("=" * 106)

    for s in summaries:
        print(
            f"d={s['deadband_c']:.2f}C "
            f"energy={s['hvac_energy_proxy_kwh_mean']:9.3f}kWh "
            f"dE={s['hvac_energy_delta_pct_vs_anchor_mean']:+8.3f}% "
            f"return={s['return_sum_mean']:10.3f} "
            f"dR={s['return_delta_vs_anchor_mean']:+9.3f} "
            f"cost_mean={s['cost_sum_raw_mean']:8.4f} "
            f"cost_max={s['cost_sum_raw_max']:8.4f} "
            f"fail={s['budget_fail_rate']:.3f} "
            f"viol={s['violation_rate_mean']:.4f} "
            f"meanDev={s['true_mean_abs_dev_c_mean']:.3f}C "
            f"maxDev={s['true_max_abs_dev_c_max']:.3f}C "
            f"zeroA={s['zero_zone_action_fraction_mean']:.3f}"
        )

    print()
    print("EPISODE CSV:", EPISODE_CSV)
    print("SHA256:", sha256(EPISODE_CSV))
    print("SUMMARY CSV:", SUMMARY_CSV)
    print("SHA256:", sha256(SUMMARY_CSV))
    print("MANIFEST:", MANIFEST)
    print("SHA256:", sha256(MANIFEST))


if __name__ == "__main__":
    main()
