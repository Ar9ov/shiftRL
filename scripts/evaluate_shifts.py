from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from shiftsafe.evaluation import evaluate_policy_episode, summarize_episode_metrics
from shiftsafe.policies import ThermostatPolicy
from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building
from shiftsafe.splits import make_interleaved_day_split, evenly_spaced_subset


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate validated reference controllers under deployment shifts."
    )
    p.add_argument(
        "--shifts",
        nargs="+",
        choices=sorted(SHIFT_PRESETS),
        default=[
            "iid",
            "winter",
            "summer",
            "heat_2c",
            "heat_4c",
            "heat_6c",
            "heat_8c",
            "hvac_90",
            "hvac_75",
            "hvac_50",
            "sensor_bias_1c",
            "sensor_bias_2c",
            "sensor_bias_3c",
            "compound_hot",
            "compound_severe",
        ],
    )
    p.add_argument(
        "--kps",
        type=float,
        nargs="+",
        default=[0.05, 0.10, 0.25, 0.30, 0.35],
    )
    p.add_argument(
        "--num-test-days",
        type=int,
        default=None,
        help="Use N evenly spaced seeds from the frozen 54-day IID test set.",
    )
    p.add_argument("--comfort-band-c", type=float, default=2.0)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/shifts_v1_1"),
    )
    return p.parse_args()



def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split = make_interleaved_day_split()
    test_days = evenly_spaced_subset(list(split.test), args.num_test_days)

    print(f"Frozen IID test days used: {len(test_days)}")
    print("Seeds:", test_days)
    print()

    episode_rows: list[dict] = []
    summary_rows: list[dict] = []

    for kp in args.kps:
        policy_name = f"thermostat_kp_{kp:.2f}"

        for shift_name in args.shifts:
            shift = SHIFT_PRESETS[shift_name]
            env = make_shifted_sustaingym_building(
                shift,
                comfort_band_c=args.comfort_band_c,
            )

            policy = ThermostatPolicy(
                num_zones=env.num_zones,
                target_c=np.asarray(env.parameters["target"], dtype=np.float32),
                kp=float(kp),
            )

            metrics = []
            for seed in test_days:
                m = evaluate_policy_episode(
                    env,
                    policy,
                    seed=seed,
                    policy_name=policy_name,
                )
                metrics.append(m)

                row = m.to_dict()
                row["shift"] = shift_name
                episode_rows.append(row)

            summary = summarize_episode_metrics(metrics)
            summary["shift"] = shift_name
            summary["kp"] = float(kp)
            summary_rows.append(summary)

            print(
                f"{policy_name:20s} {shift_name:16s} "
                f"reward={summary['reward_mean_mean']:9.4f}  "
                f"cost={summary['cost_mean_mean']:8.4f}  "
                f"CVaR95={summary['cost_cvar95_mean']:8.4f}  "
                f"zone-frac={summary['mean_zone_violation_fraction_mean']:8.4f}  "
                f"any-zone={summary['any_zone_violation_rate_mean']:8.4f}  "
                f"|a|={summary['mean_abs_action_mean']:8.4f}"
            )

            env.close()

    iid_by_policy = {
        row["policy"]: row
        for row in summary_rows
        if row["shift"] == "iid"
    }

    for row in summary_rows:
        iid = iid_by_policy.get(row["policy"])
        if iid is None:
            row["safety_generalization_gap_cost"] = float("nan")
            row["safety_generalization_gap_cvar95"] = float("nan")
            row["violation_generalization_gap"] = float("nan")
            row["reward_shift_delta"] = float("nan")
            continue

        row["safety_generalization_gap_cost"] = (
            float(row["cost_mean_mean"]) - float(iid["cost_mean_mean"])
        )
        row["safety_generalization_gap_cvar95"] = (
            float(row["cost_cvar95_mean"]) - float(iid["cost_cvar95_mean"])
        )
        row["violation_generalization_gap"] = (
            float(row["mean_zone_violation_fraction_mean"])
            - float(iid["mean_zone_violation_fraction_mean"])
        )
        row["reward_shift_delta"] = (
            float(row["reward_mean_mean"]) - float(iid["reward_mean_mean"])
        )

    episode_path = args.output_dir / "episode_metrics.csv"
    summary_path = args.output_dir / "summary.csv"
    manifest_path = args.output_dir / "manifest.json"

    write_csv(episode_path, episode_rows)
    write_csv(summary_path, summary_rows)

    manifest = {
        "version": "shifts_v1_2",
        "test_day_sampling": "evenly_spaced_over_frozen_iid_test_set",
        "test_day_seeds": test_days,
        "num_test_days": len(test_days),
        "comfort_band_c": args.comfort_band_c,
        "kps": args.kps,
        "shifts": {name: SHIFT_PRESETS[name].to_dict() for name in args.shifts},
        "primary_generalization_metric": "safety_generalization_gap_cost",
        "definition": "shifted mean true-temperature setpoint-excess cost minus IID mean cost",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    print()
    print("Saved:", episode_path)
    print("Saved:", summary_path)
    print("Saved:", manifest_path)


if __name__ == "__main__":
    main()
