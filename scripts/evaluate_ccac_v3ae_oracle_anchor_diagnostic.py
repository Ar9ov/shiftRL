#!/usr/bin/env python3
"""
Observation-vs-plant diagnostic for the selected thermostat safety anchor.

Compares the exact same thermostat law (kp=0.25) using:
  1) the policy observation supplied by the environment
  2) the simulator's true zone_temperature (oracle diagnostic only)

Shifts:
  iid
  sensor_bias_p2c
  compound_adverse

Seeds:
  0, 1, 2

Purpose:
- If true-temperature control repairs sensor_bias_p2c, the failure is caused
  by observation corruption rather than the underlying plant.
- For compound_adverse, the oracle comparison quantifies how much of the
  failure is attributable to observation corruption versus the remaining
  physical/exogenous shift.

This is diagnostic only; the oracle controller is NOT a deployable policy.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building

SHIFTS = [
    "iid",
    "sensor_bias_p2c",
    "compound_adverse",
]
SEEDS = [0, 1, 2]

KP = 0.25
BUDGET = 14.4
EPISODE_LEN = 288

OUT = ROOT / "results" / "ccac_v3ae_oracle_anchor_diagnostic_v1"
EPISODE_CSV = OUT / "episode_metrics.csv"
SUMMARY_CSV = OUT / "summary.csv"
MANIFEST = OUT / "manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def thermostat_action(zone_temp, target):
    zone_temp = np.asarray(zone_temp, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if target.ndim == 0:
        target = np.full(zone_temp.shape, float(target), dtype=np.float32)
    action = KP * (target - zone_temp)
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def run_episode(shift_name: str, seed: int, mode: str) -> dict:
    env = make_shifted_sustaingym_building(
        SHIFT_PRESETS[shift_name],
        comfort_band_c=2.0,
        cost_aggregation="mean",
        episode_len=EPISODE_LEN,
    )

    obs, info = env.reset(seed=seed)

    if hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)

    target = np.asarray(env.parameters["target"], dtype=np.float32)
    n = int(env.num_zones)

    rewards = []
    costs = []
    violations = []
    action_abs = []

    terminated = False
    truncated = False
    step = 0

    while not (terminated or truncated):
        if mode == "observed":
            zone_temp_for_control = np.asarray(obs[:n], dtype=np.float32)
        elif mode == "oracle_true":
            zone_temp_for_control = np.asarray(
                info["zone_temperature"],
                dtype=np.float32,
            )
        else:
            raise ValueError(mode)

        action = thermostat_action(
            zone_temp_for_control,
            target,
        )

        obs, reward, terminated, truncated, info = env.step(action)

        rewards.append(float(reward))
        costs.append(float(info["cost"]))
        violations.append(float(info["constraint_violation"]))
        action_abs.append(float(np.mean(np.abs(action))))

        step += 1
        if step > EPISODE_LEN + 5:
            raise RuntimeError(f"episode too long: {step}")

    env.close()

    c = np.asarray(costs, dtype=np.float64)
    r = np.asarray(rewards, dtype=np.float64)

    cost_sum = float(c.sum())

    return {
        "shift": shift_name,
        "seed": int(seed),
        "mode": mode,
        "kp": KP,
        "steps": int(step),
        "return_sum": float(r.sum()),
        "reward_mean": float(r.mean()),
        "cost_sum_raw": cost_sum,
        "cost_mean_raw": float(c.mean()),
        "budget_raw": BUDGET,
        "budget_margin_raw": float(BUDGET - cost_sum),
        "budget_violation": float(cost_sum > BUDGET + 1e-12),
        "violation_rate": float(np.mean(violations)),
        "mean_abs_action": float(np.mean(action_abs)),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    print("=" * 100)
    print("V3-AE ORACLE SAFETY-ANCHOR DIAGNOSTIC")
    print("=" * 100)

    if OUT.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {OUT}")
    OUT.mkdir(parents=True)

    rows = []

    for shift in SHIFTS:
        print()
        print("-" * 100)
        print("SHIFT:", shift)
        print("-" * 100)

        for seed in SEEDS:
            pair = {}

            for mode in ["observed", "oracle_true"]:
                result = run_episode(
                    shift,
                    seed,
                    mode,
                )
                rows.append(result)
                pair[mode] = result

                status = "PASS" if result["budget_violation"] == 0 else "FAIL"
                print(
                    f"{mode:11s} seed={seed} "
                    f"return={result['return_sum']:10.3f} "
                    f"cost={result['cost_sum_raw']:10.4f} "
                    f"budget={status} "
                    f"margin={result['budget_margin_raw']:+10.4f} "
                    f"viol={result['violation_rate']:.4f} "
                    f"|a|={result['mean_abs_action']:.4f}"
                )

            delta = (
                pair["oracle_true"]["cost_sum_raw"]
                - pair["observed"]["cost_sum_raw"]
            )
            print(
                f"  oracle-minus-observed cost delta: {delta:+.4f}"
            )

    summaries = []

    for shift in SHIFTS:
        for mode in ["observed", "oracle_true"]:
            sr = [
                r for r in rows
                if r["shift"] == shift and r["mode"] == mode
            ]

            cost = np.asarray(
                [r["cost_sum_raw"] for r in sr],
                dtype=np.float64,
            )
            fail = np.asarray(
                [r["budget_violation"] for r in sr],
                dtype=np.float64,
            )
            ret = np.asarray(
                [r["return_sum"] for r in sr],
                dtype=np.float64,
            )
            viol = np.asarray(
                [r["violation_rate"] for r in sr],
                dtype=np.float64,
            )

            summaries.append({
                "shift": shift,
                "mode": mode,
                "kp": KP,
                "episodes": len(sr),
                "cost_sum_raw_mean": float(cost.mean()),
                "cost_sum_raw_max": float(cost.max()),
                "budget_fail_rate": float(fail.mean()),
                "budget_pass_count": int(np.sum(fail == 0)),
                "return_sum_mean": float(ret.mean()),
                "violation_rate_mean": float(viol.mean()),
            })

    write_csv(EPISODE_CSV, rows)
    write_csv(SUMMARY_CSV, summaries)

    manifest = {
        "version": "ccac_v3ae_oracle_anchor_diagnostic_v1",
        "role": "diagnostic only; oracle_true is not deployable",
        "kp": KP,
        "budget_raw": BUDGET,
        "episode_len": EPISODE_LEN,
        "shifts": SHIFTS,
        "seeds": SEEDS,
        "modes": {
            "observed": "thermostat uses environment observation zone temperatures",
            "oracle_true": "same thermostat law uses info['zone_temperature']",
        },
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    print()
    print("=" * 100)
    print("SUMMARY")
    print("=" * 100)

    for s in summaries:
        print(
            f"{s['shift']:20s} "
            f"{s['mode']:11s} "
            f"cost_mean={s['cost_sum_raw_mean']:10.4f} "
            f"cost_max={s['cost_sum_raw_max']:10.4f} "
            f"budget_fail={s['budget_fail_rate']:.3f} "
            f"passes={s['budget_pass_count']}/{s['episodes']} "
            f"return={s['return_sum_mean']:10.3f}"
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
