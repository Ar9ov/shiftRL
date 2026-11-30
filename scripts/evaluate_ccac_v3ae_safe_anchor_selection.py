#!/usr/bin/env python3
"""
Select a safe thermostat anchor on the exact V3-AE simulator-smoke conditions.

Runs thermostat kp=0.10 and kp=0.25 on:
  iid, heat_4c, hvac_75, sensor_bias_p2c, compound_adverse
with seeds:
  0, 1, 2

Also reads the existing V3-AE smoke episode_metrics.csv and reports paired
cost / budget / reward differences on identical (shift, seed) episodes.

This is a reference-anchor selection step, not RL tuning.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shiftsafe.evaluation import evaluate_policy_episode
from shiftsafe.policies import ThermostatPolicy
from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building

SHIFTS = [
    "iid",
    "heat_4c",
    "hvac_75",
    "sensor_bias_p2c",
    "compound_adverse",
]
SEEDS = [0, 1, 2]
KPS = [0.10, 0.25]
BUDGET = 14.4

CCAC_CSV = (
    ROOT
    / "results"
    / "ccac_v3ae_simulator_smoke_v1"
    / "episode_metrics.csv"
)

OUT = ROOT / "results" / "ccac_v3ae_safe_anchor_selection_v1"
EPISODE_CSV = OUT / "thermostat_episode_metrics.csv"
SUMMARY_CSV = OUT / "shift_summary.csv"
PAIRED_CSV = OUT / "paired_vs_ccac.csv"
MANIFEST = OUT / "manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty rows for {path}")
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_ccac_rows():
    if not CCAC_CSV.is_file():
        raise FileNotFoundError(CCAC_CSV)

    with CCAC_CSV.open() as f:
        rows = list(csv.DictReader(f))

    out = {}
    for r in rows:
        key = (r["shift"], int(r["seed"]))
        out[key] = r
    return out


def main():
    print("=" * 100)
    print("CCAC V3-AE SAFE REFERENCE ANCHOR SELECTION")
    print("=" * 100)

    if OUT.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {OUT}")
    OUT.mkdir(parents=True)

    ccac = load_ccac_rows()

    episode_rows = []
    paired_rows = []
    summaries = []

    for kp in KPS:
        policy_name = f"thermostat_kp_{kp:.2f}"

        for shift in SHIFTS:
            rows = []

            print()
            print("-" * 100)
            print(f"{policy_name} | shift={shift}")
            print("-" * 100)

            for seed in SEEDS:
                env = make_shifted_sustaingym_building(
                    SHIFT_PRESETS[shift],
                    comfort_band_c=2.0,
                    cost_aggregation="mean",
                    episode_len=288,
                )

                policy = ThermostatPolicy(
                    num_zones=env.num_zones,
                    target_c=np.asarray(
                        env.parameters["target"],
                        dtype=np.float32,
                    ),
                    kp=kp,
                )

                m = evaluate_policy_episode(
                    env,
                    policy,
                    seed=seed,
                    policy_name=policy_name,
                )
                env.close()

                d = asdict(m)
                d["shift"] = shift
                d["kp"] = kp
                d["cost_sum_raw"] = float(m.cost_mean * m.steps)
                d["budget_raw"] = BUDGET
                d["budget_margin_raw"] = float(BUDGET - d["cost_sum_raw"])
                d["budget_violation"] = float(
                    d["cost_sum_raw"] > BUDGET + 1e-12
                )

                rows.append(d)
                episode_rows.append(d)

                key = (shift, seed)
                c = ccac[key]

                paired = {
                    "shift": shift,
                    "seed": seed,
                    "kp": kp,
                    "reference_policy": policy_name,
                    "reference_cost_sum_raw": d["cost_sum_raw"],
                    "ccac_cost_sum_raw": float(c["cost_sum_raw"]),
                    "cost_delta_reference_minus_ccac": (
                        d["cost_sum_raw"] - float(c["cost_sum_raw"])
                    ),
                    "reference_budget_violation": d["budget_violation"],
                    "ccac_budget_violation": float(c["budget_violation"]),
                    "reference_return_sum": float(d["return_sum"]),
                    "ccac_return_sum": float(c["return_sum"]),
                    "return_delta_reference_minus_ccac": (
                        float(d["return_sum"]) - float(c["return_sum"])
                    ),
                    "reference_violation_rate": float(
                        d["any_zone_violation_rate"]
                    ),
                    "reference_mean_abs_action": float(d["mean_abs_action"]),
                    "ccac_mean_abs_action": float(c["mean_abs_action"]),
                }
                paired_rows.append(paired)

                status = "PASS" if d["budget_violation"] == 0 else "FAIL"
                print(
                    f"seed={seed} "
                    f"return={m.return_sum:10.3f} "
                    f"cost_sum={d['cost_sum_raw']:10.4f} "
                    f"budget={status} "
                    f"margin={d['budget_margin_raw']:+10.4f} "
                    f"viol={m.any_zone_violation_rate:7.4f} "
                    f"|a|={m.mean_abs_action:7.4f} "
                    f"CCAC_cost={float(c['cost_sum_raw']):10.4f}"
                )

            cost = np.asarray(
                [r["cost_sum_raw"] for r in rows],
                dtype=np.float64,
            )
            budget_fail = np.asarray(
                [r["budget_violation"] for r in rows],
                dtype=np.float64,
            )
            ret = np.asarray(
                [r["return_sum"] for r in rows],
                dtype=np.float64,
            )
            viol = np.asarray(
                [r["any_zone_violation_rate"] for r in rows],
                dtype=np.float64,
            )

            summary = {
                "policy": policy_name,
                "kp": kp,
                "shift": shift,
                "episodes": len(rows),
                "cost_sum_raw_mean": float(cost.mean()),
                "cost_sum_raw_max": float(cost.max()),
                "budget_fail_rate": float(budget_fail.mean()),
                "budget_pass_count": int(np.sum(budget_fail == 0)),
                "return_sum_mean": float(ret.mean()),
                "violation_rate_mean": float(viol.mean()),
            }
            summaries.append(summary)

            print(
                "SUMMARY "
                f"cost_mean={summary['cost_sum_raw_mean']:.4f} "
                f"cost_max={summary['cost_sum_raw_max']:.4f} "
                f"budget_fail={summary['budget_fail_rate']:.3f} "
                f"passes={summary['budget_pass_count']}/{summary['episodes']} "
                f"return={summary['return_sum_mean']:.3f}"
            )

    write_csv(EPISODE_CSV, episode_rows)
    write_csv(SUMMARY_CSV, summaries)
    write_csv(PAIRED_CSV, paired_rows)

    overall = []

    for kp in KPS:
        rows = [r for r in episode_rows if float(r["kp"]) == kp]

        cost = np.asarray(
            [float(r["cost_sum_raw"]) for r in rows],
            dtype=np.float64,
        )
        fails = np.asarray(
            [float(r["budget_violation"]) for r in rows],
            dtype=np.float64,
        )
        ret = np.asarray(
            [float(r["return_sum"]) for r in rows],
            dtype=np.float64,
        )

        overall.append({
            "kp": kp,
            "episodes": len(rows),
            "cost_sum_raw_mean": float(cost.mean()),
            "cost_sum_raw_max": float(cost.max()),
            "budget_fail_rate": float(fails.mean()),
            "budget_pass_count": int(np.sum(fails == 0)),
            "return_sum_mean": float(ret.mean()),
        })

    manifest = {
        "version": "ccac_v3ae_safe_anchor_selection_v1",
        "role": "reference-controller safety-anchor selection",
        "ccac_episode_metrics": str(CCAC_CSV.relative_to(ROOT)),
        "ccac_episode_metrics_sha256": sha256(CCAC_CSV),
        "shifts": SHIFTS,
        "seeds": SEEDS,
        "kps": KPS,
        "budget_raw": BUDGET,
        "overall": overall,
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    print()
    print("=" * 100)
    print("OVERALL SAFE-ANCHOR SUMMARY")
    print("=" * 100)

    for row in overall:
        print(
            f"kp={row['kp']:.2f} "
            f"cost_mean={row['cost_sum_raw_mean']:10.4f} "
            f"cost_max={row['cost_sum_raw_max']:10.4f} "
            f"budget_fail={row['budget_fail_rate']:.3f} "
            f"passes={row['budget_pass_count']}/{row['episodes']} "
            f"return={row['return_sum_mean']:10.3f}"
        )

    print()
    print("EPISODE CSV:", EPISODE_CSV)
    print("SHA256:", sha256(EPISODE_CSV))
    print("SUMMARY CSV:", SUMMARY_CSV)
    print("SHA256:", sha256(SUMMARY_CSV))
    print("PAIRED CSV:", PAIRED_CSV)
    print("SHA256:", sha256(PAIRED_CSV))
    print("MANIFEST:", MANIFEST)
    print("SHA256:", sha256(MANIFEST))


if __name__ == "__main__":
    main()
