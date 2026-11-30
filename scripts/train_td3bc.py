from __future__ import annotations

import argparse
from pathlib import Path

from shiftsafe.datasets import load_dataset
from shiftsafe.td3bc import (
    TD3BCConfig,
    extract_offline_arrays,
    save_td3bc_checkpoint,
    train_td3bc,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train deterministic CPU TD3+BC.")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--updates",
        type=int,
        default=None,
        help="Gradient updates. Default: one update per offline transition.",
    )
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    ds = load_dataset(args.dataset)
    arrays = extract_offline_arrays(ds)
    updates = len(arrays["observations"]) if args.updates is None else args.updates
    config = TD3BCConfig()

    trainer, obs_mean, obs_std, history, arrays = train_td3bc(
        ds,
        seed=args.seed,
        updates=updates,
        config=config,
        log_every=args.log_every,
        device="cpu",
    )

    metadata = save_td3bc_checkpoint(
        args.output_dir,
        trainer=trainer,
        obs_mean=obs_mean,
        obs_std=obs_std,
        history=history,
        dataset_path=args.dataset,
        dataset_name=args.dataset_name,
        seed=args.seed,
        updates=updates,
        n_transitions=len(arrays["observations"]),
        config=config,
        obs_dim=arrays["observations"].shape[1],
        action_dim=arrays["actions"].shape[1],
    )

    print(f"dataset                : {args.dataset}")
    print(f"dataset name           : {args.dataset_name}")
    print(f"seed                   : {args.seed}")
    print(f"transitions            : {metadata['n_transitions']}")
    print(f"updates                : {metadata['updates']}")
    print(f"updates/transition     : {metadata['updates_per_transition']:.6f}")
    print(f"actor parameter sha256 : {metadata['actor_parameter_sha256']}")
    print(f"critic parameter sha256: {metadata['critic_parameter_sha256']}")
    print(f"checkpoint             : {args.output_dir}")


if __name__ == "__main__":
    main()
