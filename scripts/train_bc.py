from __future__ import annotations

import argparse
from pathlib import Path

import torch

from shiftsafe.bc import BCConfig, save_bc_checkpoint, train_bc
from shiftsafe.datasets import load_dataset


def parse_args():
    p = argparse.ArgumentParser(description="Train deterministic CPU Behavioral Cloning.")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--dataset-name", type=str, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--hidden-sizes", type=int, nargs="+", default=[256, 256])
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()

    # Keep CPU kernels reproducible and avoid thread-count-dependent reductions.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    ds = load_dataset(args.dataset)

    config = BCConfig(
        hidden_sizes=tuple(args.hidden_sizes),
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )

    model, obs_mean, obs_std, history = train_bc(
        ds.observations,
        ds.actions,
        seed=args.seed,
        config=config,
        device="cpu",
    )

    metadata = save_bc_checkpoint(
        args.output_dir,
        model=model,
        obs_mean=obs_mean,
        obs_std=obs_std,
        history=history,
        dataset_path=args.dataset,
        dataset_name=args.dataset_name,
        seed=args.seed,
        config=config,
        obs_dim=ds.observations.shape[1],
        action_dim=ds.actions.shape[1],
    )

    print(f"dataset          : {args.dataset}")
    print(f"dataset name     : {args.dataset_name}")
    print(f"seed             : {args.seed}")
    print(f"transitions      : {len(ds.rewards)}")
    print(f"epochs           : {config.epochs}")
    print(f"final train MSE  : {metadata['final_train_mse']:.8f}")
    print(f"final train MAE  : {metadata['final_train_mae']:.8f}")
    print(f"checkpoint       : {args.output_dir}")
    print(f"model sha256     : {metadata['model_sha256']}")


if __name__ == "__main__":
    main()
