from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from shiftsafe.bc import BCActor, sha256_file
from shiftsafe.bc_selection import (
    load_schedule,
    make_stratified_episode_split,
    sweep_bc_epochs,
)
from shiftsafe.datasets import load_dataset


def parse_args():
    p = argparse.ArgumentParser(
        description="Offline-only BC epoch selection diagnostic."
    )
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--checkpoints",
        type=int,
        nargs="+",
        default=[1, 2, 5, 10, 20, 30, 40, 50],
    )
    p.add_argument("--split-seed", type=int, default=20261008)
    p.add_argument("--validation-fraction", type=float, default=0.20)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(args.dataset)
    schedule_rows = load_schedule(args.schedule)

    behavior_by_episode = {
        int(r["episode_id"]): r["behavior"]
        for r in schedule_rows
    }
    day_by_episode = {
        int(r["episode_id"]): int(r["day_seed"])
        for r in schedule_rows
    }

    split = make_stratified_episode_split(
        schedule_rows,
        validation_fraction=args.validation_fraction,
        seed=args.split_seed,
    )

    rows, states, obs_mean, obs_std = sweep_bc_epochs(
        ds.observations,
        ds.actions,
        ds.episode_ids,
        behavior_by_episode,
        split,
        checkpoints=tuple(args.checkpoints),
        seed=args.seed,
    )

    # Write metrics.
    metrics_path = args.output_dir / "offline_validation.csv"
    with metrics_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Write split manifest.
    def summarize(ids):
        behavior_counts = Counter(behavior_by_episode[int(ep)] for ep in ids)
        quarter_counts = Counter(
            min(3, day_by_episode[int(ep)] * 4 // 365)
            for ep in ids
        )
        return {
            "episodes": len(ids),
            "behavior_counts": dict(sorted(behavior_counts.items())),
            "quarter_counts": {str(k): v for k, v in sorted(quarter_counts.items())},
        }

    split_manifest = {
        "version": "bc_offline_selection_v1",
        "dataset_name": args.dataset_name,
        "dataset_sha256": sha256_file(args.dataset),
        "schedule_sha256": sha256_file(args.schedule),
        "seed": args.seed,
        "split_seed": args.split_seed,
        "validation_fraction": args.validation_fraction,
        "checkpoints": args.checkpoints,
        "selection_data": "offline training episodes only",
        "normalization_fit": "train episodes only",
        "train_episode_ids": list(split.train_episode_ids),
        "validation_episode_ids": list(split.validation_episode_ids),
        "train_summary": summarize(split.train_episode_ids),
        "validation_summary": summarize(split.validation_episode_ids),
    }
    (args.output_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2, sort_keys=True) + "\n"
    )

    # Save checkpoint states for later simulator diagnostics. These are not
    # selected using simulator rollouts.
    checkpoint_root = args.output_dir / "checkpoints"
    checkpoint_root.mkdir(exist_ok=True)

    for epoch, state in states.items():
        d = checkpoint_root / f"epoch_{epoch:02d}"
        d.mkdir(exist_ok=True)

        # Infer dims from dataset and fixed architecture.
        model = BCActor(
            obs_dim=ds.observations.shape[1],
            action_dim=ds.actions.shape[1],
            hidden_sizes=(256, 256),
        )
        model.load_state_dict(state)
        torch.save(model.state_dict(), d / "model.pt")
        np.savez_compressed(
            d / "normalization.npz",
            obs_mean=obs_mean.astype(np.float32),
            obs_std=obs_std.astype(np.float32),
        )
        meta = {
            "algorithm": "behavioral_cloning",
            "version": "bc_offline_selection_v1",
            "dataset_name": args.dataset_name,
            "dataset_path": str(args.dataset),
            "dataset_sha256": sha256_file(args.dataset),
            "seed": args.seed,
            "obs_dim": int(ds.observations.shape[1]),
            "action_dim": int(ds.actions.shape[1]),
            "hidden_sizes": [256, 256],
            "epoch": int(epoch),
            "training_scope": "offline-selection train episodes only",
            "normalization": "fit on offline-selection train episodes only",
            "model_sha256": sha256_file(d / "model.pt"),
        }
        (d / "metadata.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n"
        )

    print("Offline BC selection split")
    print("--------------------------")
    print("train episodes      :", len(split.train_episode_ids))
    print("validation episodes :", len(split.validation_episode_ids))
    print()

    print(
        f"{'epoch':>5s} "
        f"{'train_mse':>12s} "
        f"{'val_mse':>12s} "
        f"{'val_mae':>12s} "
        f"{'macro_beh_mse':>14s}"
    )
    for r in rows:
        print(
            f"{int(r['epoch']):5d} "
            f"{r['train_mse']:12.7f} "
            f"{r['validation_mse']:12.7f} "
            f"{r['validation_mae']:12.7f} "
            f"{r['validation_macro_behavior_mse']:14.7f}"
        )

    best_micro = min(rows, key=lambda r: r["validation_mse"])
    best_macro = min(rows, key=lambda r: r["validation_macro_behavior_mse"])

    print()
    print(
        "best offline micro-MSE epoch :",
        int(best_micro["epoch"]),
        f"(val MSE={best_micro['validation_mse']:.7f})",
    )
    print(
        "best offline macro-MSE epoch :",
        int(best_macro["epoch"]),
        f"(macro={best_macro['validation_macro_behavior_mse']:.7f})",
    )
    print()
    print("Saved:", metrics_path)
    print("Saved:", args.output_dir / "split_manifest.json")
    print("Saved checkpoints:", checkpoint_root)


if __name__ == "__main__":
    main()
