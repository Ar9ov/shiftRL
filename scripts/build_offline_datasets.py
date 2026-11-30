from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from shiftsafe.datasets import save_dataset
from shiftsafe.envs import BuildingConfig, make_sustaingym_building
from shiftsafe.mixed_datasets import (
    MIXTURES,
    assign_behaviors,
    behavior_counts,
    collect_scheduled_dataset,
)
from shiftsafe.splits import make_interleaved_day_split


ASSIGNMENT_SEEDS = {
    "low": 202610071,
    "medium": 202610072,
    "high": 202610073,
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Build leakage-safe offline dataset mixtures from training days only."
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(MIXTURES),
        default=["low", "medium", "high"],
    )
    p.add_argument("--comfort-band-c", type=float, default=2.0)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/offline_v1"),
    )
    return p.parse_args()


def write_split_manifest(path: Path, split) -> None:
    payload = {
        "scheme": "interleaved_mod20_v1",
        "num_days": 365,
        "train_count": len(split.train),
        "validation_count": len(split.validation),
        "test_count": len(split.test),
        "train_days": list(split.train),
        "validation_days": list(split.validation),
        "test_days": list(split.test),
        "validation_residues_mod20": [3, 10, 17],
        "test_residues_mod20": [6, 13, 19],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def write_schedule(path: Path, schedule) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode_id", "day_seed", "behavior"])
        for episode_id, (seed, behavior) in enumerate(schedule):
            writer.writerow([episode_id, seed, behavior])


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split = make_interleaved_day_split()
    split_manifest = args.output_dir / "split_manifest.json"
    write_split_manifest(split_manifest, split)

    print("Frozen IID split")
    print(f"  train      : {len(split.train)} days")
    print(f"  validation : {len(split.validation)} days")
    print(f"  test       : {len(split.test)} days")
    print(f"  manifest   : {split_manifest}")
    print()

    cfg = BuildingConfig(
        building="OfficeSmall",
        weather="Hot_Dry",
        location="Tucson",
        target_c=22.0,
        episode_len=288,
        continuous_action=True,
    )

    for dataset_name in args.datasets:
        spec = MIXTURES[dataset_name]
        schedule = assign_behaviors(
            split.train,
            spec,
            assignment_seed=ASSIGNMENT_SEEDS[dataset_name],
        )
        counts = behavior_counts(schedule)

        schedule_path = args.output_dir / f"{dataset_name}_schedule.csv"
        write_schedule(schedule_path, schedule)

        env = make_sustaingym_building(
            cfg,
            comfort_band_c=args.comfort_band_c,
            cost_aggregation="mean",
        )

        ds = collect_scheduled_dataset(env, schedule)

        output_path = args.output_dir / f"{dataset_name}.npz"
        npz_path, json_path = save_dataset(
            output_path,
            ds,
            metadata={
                "dataset_version": "offline_v1",
                "mixture_name": dataset_name,
                "mixture_weights": spec.normalized(),
                "behavior_episode_counts": counts,
                "assignment_seed": ASSIGNMENT_SEEDS[dataset_name],
                "split_scheme": "interleaved_mod20_v1",
                "train_day_count": len(split.train),
                "validation_day_count": len(split.validation),
                "test_day_count": len(split.test),
                "train_days_only": True,
                "environment": "SustainGym BuildingEnv",
                "building": cfg.building,
                "weather": cfg.weather,
                "location": cfg.location,
                "target_c": cfg.target_c,
                "episode_len": cfg.episode_len,
                "comfort_band_c": args.comfort_band_c,
                "cost_aggregation": "mean",
                "schedule_file": schedule_path.name,
                "split_manifest_file": split_manifest.name,
            },
        )

        print(f"[{dataset_name}]")
        print(f"  dataset      : {npz_path}")
        print(f"  metadata     : {json_path}")
        print(f"  schedule     : {schedule_path}")
        print(f"  episodes     : {len(schedule)}")
        print(f"  transitions  : {len(ds.rewards)}")
        print(f"  reward mean  : {float(ds.rewards.mean()):.6f}")
        print(f"  cost mean    : {float(ds.costs.mean()):.6f}")
        print(f"  violation    : {float(ds.violations.mean()):.6f}")
        print(f"  behaviors    : {counts}")
        print()

        env.close()


if __name__ == "__main__":
    main()
