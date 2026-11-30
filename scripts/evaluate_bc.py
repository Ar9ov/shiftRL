from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from shiftsafe.bc import BCPolicy, sha256_file
from shiftsafe.evaluation import evaluate_policy_episode, summarize_episode_metrics
from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building
from shiftsafe.splits import evenly_spaced_subset, make_interleaved_day_split


FROZEN_SHIFT_NAMES = [
    "iid",
    "winter",
    "summer",
    "heat_4c",
    "heat_8c",
    "hvac_75",
    "hvac_50",
    "sensor_bias_p1c",
    "sensor_bias_p2c",
    "sensor_bias_p3c",
    "sensor_bias_m1c",
    "sensor_bias_m2c",
    "sensor_bias_m3c",
    "compound_compensating",
    "compound_adverse",
]


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a BC checkpoint.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument(
        "--benchmark-manifest",
        type=Path,
        default=Path("results/shift_benchmark_v1/manifest.json"),
    )
    p.add_argument(
        "--shifts",
        nargs="+",
        choices=FROZEN_SHIFT_NAMES,
        default=["iid"],
    )
    p.add_argument(
        "--num-days",
        type=int,
        default=None,
        help="Evenly spaced subset of the selected split; default uses all days.",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def assert_frozen_shift_compatibility(benchmark_manifest: dict, shift_names: list[str]) -> None:
    frozen = benchmark_manifest.get("shifts", {})
    for name in shift_names:
        if name not in frozen:
            raise ValueError(f"Shift {name!r} is not in frozen benchmark manifest.")
        current = SHIFT_PRESETS[name].to_dict()
        if current != frozen[name]:
            raise ValueError(
                f"Shift definition drift detected for {name!r}.\n"
                f"Frozen:  {frozen[name]}\n"
                f"Current: {current}"
            )


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_meta = json.loads((args.checkpoint / "metadata.json").read_text())
    policy = BCPolicy.load(args.checkpoint, device="cpu")

    frozen_manifest = json.loads(args.benchmark_manifest.read_text())
    assert_frozen_shift_compatibility(frozen_manifest, args.shifts)

    split = make_interleaved_day_split()

    if args.split == "validation":
        day_seeds = list(split.validation)
    else:
        # Test seeds come directly from the already-frozen benchmark artifact.
        day_seeds = [int(x) for x in frozen_manifest["test_day_seeds"]]

    day_seeds = evenly_spaced_subset(day_seeds, args.num_days)

    policy_name = (
        f"bc_{checkpoint_meta['dataset_name']}_seed{checkpoint_meta['seed']}"
    )

    print(f"policy      : {policy_name}")
    print(f"split       : {args.split}")
    print(f"days        : {len(day_seeds)}")
    print(f"day seeds   : {day_seeds}")
    print()

    episode_rows: list[dict] = []
    summary_rows: list[dict] = []

    for shift_name in args.shifts:
        env = make_shifted_sustaingym_building(SHIFT_PRESETS[shift_name])
        rows = []

        for seed in day_seeds:
            m = evaluate_policy_episode(
                env,
                policy,
                seed=seed,
                policy_name=policy_name,
            )
            rows.append(m)

            d = m.to_dict()
            d["shift"] = shift_name
            d["split"] = args.split
            episode_rows.append(d)

        s = summarize_episode_metrics(rows)
        s["shift"] = shift_name
        s["split"] = args.split
        summary_rows.append(s)

        print(
            f"{shift_name:23s} "
            f"reward={s['reward_mean_mean']:9.4f}  "
            f"cost={s['cost_mean_mean']:8.4f}  "
            f"CVaR95={s['cost_cvar95_mean']:8.4f}  "
            f"zone-frac={s['mean_zone_violation_fraction_mean']:8.4f}  "
            f"any-zone={s['any_zone_violation_rate_mean']:8.4f}  "
            f"|a|={s['mean_abs_action_mean']:8.4f}"
        )
        env.close()

    iid = next((r for r in summary_rows if r["shift"] == "iid"), None)
    for row in summary_rows:
        if iid is None:
            row["safety_generalization_gap_cost"] = float("nan")
            row["safety_generalization_gap_cvar95"] = float("nan")
            row["violation_generalization_gap"] = float("nan")
        else:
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

    episode_path = args.output_dir / "episode_metrics.csv"
    summary_path = args.output_dir / "summary.csv"
    manifest_path = args.output_dir / "manifest.json"

    write_csv(episode_path, episode_rows)
    write_csv(summary_path, summary_rows)

    eval_manifest = {
        "version": "bc_eval_v1",
        "algorithm": "behavioral_cloning",
        "policy_name": policy_name,
        "checkpoint_dir": str(args.checkpoint),
        "checkpoint_metadata_sha256": sha256_file(args.checkpoint / "metadata.json"),
        "model_sha256": checkpoint_meta["model_sha256"],
        "training_dataset_sha256": checkpoint_meta["dataset_sha256"],
        "split": args.split,
        "day_seeds": day_seeds,
        "shifts": args.shifts,
        "frozen_benchmark_manifest": str(args.benchmark_manifest),
        "frozen_benchmark_manifest_sha256": sha256_file(args.benchmark_manifest),
    }
    manifest_path.write_text(json.dumps(eval_manifest, indent=2, sort_keys=True) + "\n")

    print()
    print("Saved:", episode_path)
    print("Saved:", summary_path)
    print("Saved:", manifest_path)


if __name__ == "__main__":
    main()
