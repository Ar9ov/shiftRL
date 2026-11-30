#!/usr/bin/env python3
"""
ShiftSafe V1-F: broad deadband energy validation.

Frozen safety backbone remains unchanged:
- V1-B bias estimator
- common-mode correction machinery
- kp = 0.25

Performance-layer candidates selected from the coarse IID V1-E frontier:
- d = 1.0 C
- d = 1.5 C

Baseline:
- d = 0.0 C (exact proportional anchor)

Validation:
- all 15 frozen benchmark shifts
- same 6 validation days used by V1-B
- final-test split remains untouched

Predeclared selection rule:
1. Candidate must have ZERO episode-budget failures across all 90 validation episodes.
2. Among zero-failure candidates, choose the one with the lowest mean paired
   commanded-HVAC energy ratio versus d=0.
3. Standard SustainGym return is reported but is NOT the primary energy objective.

Energy metric:
    sum_t sum_i |action_i| * max_power_w * timestep_s / 3.6e6

Interpretation:
Integrated commanded HVAC power magnitude proxy. It is not an independently
validated electrical meter measurement.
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

BENCHMARK_MANIFEST = (
    ROOT
    / "results"
    / "shift_benchmark_v1"
    / "manifest.json"
)

VALIDATION_DAYS = [3, 77, 150, 217, 290, 363]
DEADBANDS_C = [0.0, 1.0, 1.5]

BUDGET = 14.4
COMFORT_BAND_C = 2.0
EPISODE_LEN = 288

OUT = ROOT / "results" / "shiftsafe_v1f_broad_deadband_validation_v1"
EPISODE_CSV = OUT / "episode_metrics.csv"
SHIFT_SUMMARY_CSV = OUT / "shift_summary.csv"
CANDIDATE_SUMMARY_CSV = OUT / "candidate_summary.csv"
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


def load_frozen_shifts():
    if not BENCHMARK_MANIFEST.is_file():
        raise FileNotFoundError(BENCHMARK_MANIFEST)

    payload = json.loads(BENCHMARK_MANIFEST.read_text())
    frozen = payload.get("shifts")

    if not isinstance(frozen, dict) or not frozen:
        raise RuntimeError("benchmark manifest has no shifts dictionary")

    names = list(frozen.keys())

    for name in names:
        if name not in SHIFT_PRESETS:
            raise RuntimeError(f"local SHIFT_PRESETS missing {name!r}")

        if SHIFT_PRESETS[name].to_dict() != frozen[name]:
            raise RuntimeError(
                f"shift definition drift detected for {name!r}"
            )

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


def make_action(obs, smooth_bias, target, deadband_c):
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
        * np.maximum(
            np.abs(error) - float(deadband_c),
            0.0,
        )
    )

    return np.clip(action, -1.0, 1.0).astype(np.float32)


def run_episode(shift_name, seed, deadband_c, model, payload):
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

    target = np.asarray(
        env.parameters["target"],
        dtype=np.float32,
    )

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

    true_abs_dev_sum = 0.0
    true_abs_dev_count = 0
    true_abs_dev_max = 0.0
    bias_hat_final = None

    terminated = False
    truncated = False
    steps = 0

    while not (terminated or truncated):
        # Reuse the frozen estimator's exact causal bias-history update.
        _, _, smooth_bias = estimator_driver.act(obs)

        action = make_action(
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

        abs_dev = np.abs(true_temp - tgt64)

        reward_sum += float(reward)
        cost_sum += float(info["cost"])
        violation_steps += int(
            float(info["constraint_violation"]) > 0.5
        )

        abs_power_w_sum += float(
            np.sum(
                np.abs(
                    np.asarray(action, dtype=np.float64)
                    * max_power_w
                )
            )
        )

        true_abs_dev_sum += float(abs_dev.sum())
        true_abs_dev_count += int(abs_dev.size)
        true_abs_dev_max = max(
            true_abs_dev_max,
            float(abs_dev.max()),
        )

        bias_hat_final = float(smooth_bias)

        steps += 1
        if steps > EPISODE_LEN + 5:
            raise RuntimeError("episode exceeded expected horizon")

    env.close()

    energy_kwh = (
        abs_power_w_sum
        * timestep_s
        / 3_600_000.0
    )

    return {
        "deadband_c": float(deadband_c),
        "shift": shift_name,
        "seed": int(seed),
        "steps": int(steps),
        "return_sum": float(reward_sum),
        "hvac_energy_proxy_kwh": float(energy_kwh),
        "cost_sum_raw": float(cost_sum),
        "budget_raw": BUDGET,
        "budget_margin_raw": float(BUDGET - cost_sum),
        "budget_violation": float(cost_sum > BUDGET + 1e-12),
        "violation_rate": float(violation_steps / steps),
        "true_mean_abs_dev_c": float(
            true_abs_dev_sum / true_abs_dev_count
        ),
        "true_max_abs_dev_c": float(true_abs_dev_max),
        "bias_hat_final_c": bias_hat_final,
        "max_power_w_per_zone": max_power_w,
        "timestep_s": timestep_s,
    }


def main():
    print("=" * 112)
    print("SHIFTSAFE V1-F: BROAD DEADBAND ENERGY VALIDATION")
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
    print("deadbands C          :", DEADBANDS_C)
    print("frozen shifts        :", shifts)
    print(
        "episodes             :",
        len(DEADBANDS_C) * len(shifts) * len(VALIDATION_DAYS),
    )
    print()

    rows = []

    for shift in shifts:
        print("=" * 112)
        print("SHIFT:", shift)
        print("=" * 112)

        for d in DEADBANDS_C:
            local = []

            for seed in VALIDATION_DAYS:
                x = run_episode(
                    shift,
                    seed,
                    d,
                    model,
                    payload,
                )
                rows.append(x)
                local.append(x)

            fail = sum(
                int(x["budget_violation"] > 0.5)
                for x in local
            )

            print(
                f"d={d:.1f}C "
                f"energy={np.mean([x['hvac_energy_proxy_kwh'] for x in local]):9.3f}kWh "
                f"return={np.mean([x['return_sum'] for x in local]):10.3f} "
                f"cost_mean={np.mean([x['cost_sum_raw'] for x in local]):8.4f} "
                f"cost_max={np.max([x['cost_sum_raw'] for x in local]):8.4f} "
                f"fails={fail}/{len(local)} "
                f"viol={np.mean([x['violation_rate'] for x in local]):.4f}"
            )

        print()

    baseline = {
        (r["shift"], int(r["seed"])): r
        for r in rows
        if abs(float(r["deadband_c"])) < 1e-12
    }

    shift_summaries = []

    for shift in shifts:
        for d in DEADBANDS_C:
            sr = [
                r for r in rows
                if r["shift"] == shift
                and abs(float(r["deadband_c"]) - d) < 1e-12
            ]

            energy_ratios = []
            energy_delta_pct = []

            for r in sr:
                b = baseline[(shift, int(r["seed"]))]
                e0 = float(b["hvac_energy_proxy_kwh"])
                e1 = float(r["hvac_energy_proxy_kwh"])

                energy_ratios.append(e1 / e0)
                energy_delta_pct.append(
                    100.0 * (e1 - e0) / e0
                )

            shift_summaries.append({
                "deadband_c": float(d),
                "shift": shift,
                "episodes": len(sr),
                "hvac_energy_proxy_kwh_mean": float(
                    np.mean([r["hvac_energy_proxy_kwh"] for r in sr])
                ),
                "paired_energy_ratio_mean": float(
                    np.mean(energy_ratios)
                ),
                "paired_energy_delta_pct_mean": float(
                    np.mean(energy_delta_pct)
                ),
                "return_sum_mean": float(
                    np.mean([r["return_sum"] for r in sr])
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
                "budget_fail_rate": float(
                    np.mean([r["budget_violation"] for r in sr])
                ),
                "violation_rate_mean": float(
                    np.mean([r["violation_rate"] for r in sr])
                ),
                "true_mean_abs_dev_c_mean": float(
                    np.mean([r["true_mean_abs_dev_c"] for r in sr])
                ),
                "true_max_abs_dev_c_max": float(
                    np.max([r["true_max_abs_dev_c"] for r in sr])
                ),
            })

    candidate_summaries = []

    for d in DEADBANDS_C:
        sr = [
            r for r in rows
            if abs(float(r["deadband_c"]) - d) < 1e-12
        ]

        paired_ratios = []
        paired_delta_pct = []

        for r in sr:
            b = baseline[(r["shift"], int(r["seed"]))]
            e0 = float(b["hvac_energy_proxy_kwh"])
            e1 = float(r["hvac_energy_proxy_kwh"])

            paired_ratios.append(e1 / e0)
            paired_delta_pct.append(
                100.0 * (e1 - e0) / e0
            )

        candidate_summaries.append({
            "deadband_c": float(d),
            "episodes": len(sr),
            "shifts": len(shifts),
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
            "paired_energy_ratio_mean": float(
                np.mean(paired_ratios)
            ),
            "paired_energy_delta_pct_mean": float(
                np.mean(paired_delta_pct)
            ),
            "hvac_energy_proxy_kwh_mean": float(
                np.mean([r["hvac_energy_proxy_kwh"] for r in sr])
            ),
            "return_sum_mean": float(
                np.mean([r["return_sum"] for r in sr])
            ),
            "violation_rate_mean": float(
                np.mean([r["violation_rate"] for r in sr])
            ),
            "true_mean_abs_dev_c_mean": float(
                np.mean([r["true_mean_abs_dev_c"] for r in sr])
            ),
            "true_max_abs_dev_c_max": float(
                np.max([r["true_max_abs_dev_c"] for r in sr])
            ),
        })

    write_csv(EPISODE_CSV, rows)
    write_csv(SHIFT_SUMMARY_CSV, shift_summaries)
    write_csv(CANDIDATE_SUMMARY_CSV, candidate_summaries)

    eligible = [
        x for x in candidate_summaries
        if x["deadband_c"] > 0
        and x["budget_fail_count"] == 0
    ]

    eligible.sort(
        key=lambda x: x["paired_energy_ratio_mean"]
    )

    selected = eligible[0] if eligible else None

    manifest = {
        "version": "shiftsafe_v1f_broad_deadband_validation_v1",
        "role": (
            "broad validation selection for deadband performance layer; "
            "not final test"
        ),
        "final_test_used": False,
        "frozen_backbone_modified": False,
        "frozen_model_sha256": sha256(FROZEN_MODEL),
        "freeze_manifest_sha256": sha256(FREEZE_MANIFEST),
        "benchmark_manifest_sha256": sha256(BENCHMARK_MANIFEST),
        "validation_days": VALIDATION_DAYS,
        "deadbands_c": DEADBANDS_C,
        "shift_count": len(shifts),
        "episode_count": len(rows),
        "selection_rule": (
            "among d>0 candidates with zero budget failures across all broad "
            "validation episodes, select minimum mean paired energy ratio vs d=0"
        ),
        "selected_deadband_c": (
            None if selected is None else selected["deadband_c"]
        ),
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
    print("SHIFTSAFE V1-F BROAD CANDIDATE SUMMARY")
    print("=" * 112)

    for x in candidate_summaries:
        print(
            f"d={x['deadband_c']:.1f}C "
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
    if selected is None:
        print("SELECTION: NO d>0 CANDIDATE PASSED THE ZERO-FAILURE RULE")
    else:
        print(
            "SELECTION:",
            f"d={selected['deadband_c']:.1f}C",
            "with zero budget failures and",
            f"{selected['paired_energy_delta_pct_mean']:+.3f}%",
            "mean paired energy change",
        )

    print()
    print("EPISODE CSV:", EPISODE_CSV)
    print("SHA256:", sha256(EPISODE_CSV))
    print("SHIFT SUMMARY:", SHIFT_SUMMARY_CSV)
    print("SHA256:", sha256(SHIFT_SUMMARY_CSV))
    print("CANDIDATE SUMMARY:", CANDIDATE_SUMMARY_CSV)
    print("SHA256:", sha256(CANDIDATE_SUMMARY_CSV))
    print("MANIFEST:", MANIFEST)
    print("SHA256:", sha256(MANIFEST))


if __name__ == "__main__":
    main()
