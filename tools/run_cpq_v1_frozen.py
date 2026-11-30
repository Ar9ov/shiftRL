#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shiftsafe.cpq_v1 import (
    CPQV1,
    CPQV1Config,
    CPQV1Trainer,
    DeterministicBatchSampler,
    assert_finite_model,
    save_checkpoint,
    set_deterministic_seed,
)

EXPECTED_IMPLEMENTATION_MANIFEST_SHA256 = (
    "feb45ea0ae4b27b6847ce83d651a012c"
    "33a91d00fe0c089a173595cd1fa5202f"
)

EXPECTED_PROTOCOL_SHA256 = (
    "b2100dec75fbf8df77c028e0f2e26f606ef4274c3254d19a065dd75fcd476e54"
)

EXPECTED_SMOKE_SUMMARY_SHA256 = (
    "b35b9ab5aa4f493e062ecd3cf32f1837f646e0d83b8f6a8a06a67580bc8acba8"
)

EXPECTED_SMOKE_SHA256SUMS_SHA256 = (
    "19c2e4db859a3f052bc698424f8db7e9b8f990292b7785ec371c32c815e27475"
)

DATASET_SHA256 = {
    "high": (
        "4110a04b3e1949b52bced20db3ea7ebd"
        "94965bbd71715483257b144c1d99d5ce"
    ),
    "medium": (
        "e904945949ea340a03196f992d92dacc"
        "2dcc0b574b8d1847956a5e639427f74c"
    ),
    "low": (
        "7bcd99e3e111d284b9f587b2faa1281"
        "a1c6025ca3270d21edb5549bc74e15fd9"
    ),
}

QUALITY_ORDER = {"high": 0, "medium": 1, "low": 2}
VALID_SEEDS = {0, 1, 2, 3, 4}

LOG_STEPS = {
    1, 10, 100, 1000, 5000,
    10000, 20000, 30000, 40000, 50000,
    60000, 70000, 80000, 90000, 100000,
}

HEALTH_INTERVAL = 100
HOLDOUT_N = 2048


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_inputs() -> None:
    checks = {
        ROOT / "results" / "CPQ_V1_IMPLEMENTATION_SHA256SUMS":
            EXPECTED_IMPLEMENTATION_MANIFEST_SHA256,
        ROOT / "results" / "cpq_v1_protocol.json":
            EXPECTED_PROTOCOL_SHA256,
        ROOT / "results" / "cpq_v1_smoke_v1" / "smoke_summary.json":
            EXPECTED_SMOKE_SUMMARY_SHA256,
        ROOT / "results" / "cpq_v1_smoke_v1" / "SHA256SUMS":
            EXPECTED_SMOKE_SHA256SUMS_SHA256,
    }
    for path, expected in checks.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing frozen prerequisite: {path}")
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"frozen prerequisite hash mismatch:\n"
                f"  path={path}\n  expected={expected}\n  actual={actual}"
            )


def optimizer_is_finite(optimizer: torch.optim.Optimizer) -> bool:
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                return False
    return True


def assert_optimizer_health(model: CPQV1) -> None:
    optimizers = {
        "actor": model.actor_optimizer,
        "critic": model.critic_optimizer,
        "cost_critic": model.cost_critic_optimizer,
        "vae": model.vae_optimizer,
    }
    for name, optimizer in optimizers.items():
        if not optimizer_is_finite(optimizer):
            raise FloatingPointError(f"non-finite optimizer state: {name}")


@torch.no_grad()
def held_state_snapshot(model: CPQV1, observations: np.ndarray) -> dict[str, float]:
    x = torch.as_tensor(
        observations,
        dtype=torch.float32,
        device=model.cfg.device,
    )
    actions, _ = model.actor_forward(
        x,
        deterministic=True,
        with_logprob=False,
    )
    q, _ = model.critic.predict(x, actions)
    qc, _ = model.cost_critic.predict(x, actions)

    for name, tensor in {"actions": actions, "q": q, "qc": qc}.items():
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"non-finite held-state {name}")

    max_abs_action = float(actions.abs().max())
    if max_abs_action > model.cfg.max_action + 1e-6:
        raise AssertionError(
            f"deterministic action exceeded bound: {max_abs_action}"
        )

    return {
        "action_mean_abs": float(actions.abs().mean()),
        "action_max_abs": max_abs_action,
        "q_mean": float(q.mean()),
        "q_min": float(q.min()),
        "q_max": float(q.max()),
        "qc_mean": float(qc.mean()),
        "qc_min": float(qc.min()),
        "qc_max": float(qc.max()),
    }


def load_dataset(quality: str) -> dict[str, np.ndarray]:
    path = ROOT / "data" / "offline_v1" / f"{quality}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_sha = sha256(path)
    if actual_sha != DATASET_SHA256[quality]:
        raise RuntimeError(
            f"{quality} dataset hash mismatch: {actual_sha}"
        )

    with np.load(path) as d:
        data = {
            "observations": np.asarray(d["observations"], dtype=np.float32),
            "next_observations": np.asarray(d["next_observations"], dtype=np.float32),
            "actions": np.asarray(d["actions"], dtype=np.float32),
            "rewards": np.asarray(d["rewards"], dtype=np.float32).reshape(-1),
            "costs": np.asarray(d["costs"], dtype=np.float32).reshape(-1),
            "terminated": np.asarray(d["terminated"], dtype=bool).reshape(-1),
            "truncated": np.asarray(d["truncated"], dtype=bool).reshape(-1),
        }

    n = len(data["observations"])
    if n != 73728:
        raise AssertionError(f"expected 73728 transitions, got {n}")
    if data["observations"].shape != (73728, 10):
        raise AssertionError(data["observations"].shape)
    if data["next_observations"].shape != (73728, 10):
        raise AssertionError(data["next_observations"].shape)
    if data["actions"].shape != (73728, 6):
        raise AssertionError(data["actions"].shape)

    data["done"] = (
        data["terminated"] | data["truncated"]
    ).astype(np.float32)

    if int(data["done"].sum()) != 256:
        raise AssertionError("done count must equal 256")

    for name, arr in data.items():
        if not np.isfinite(arr).all():
            raise FloatingPointError(f"non-finite dataset array: {name}")

    if float(np.abs(data["actions"]).max()) > 1.0 + 1e-6:
        raise AssertionError("dataset action out of [-1,1]")

    data["dataset_sha256"] = np.asarray(actual_sha)
    return data


class RunningStats:
    def __init__(self) -> None:
        self.count: dict[str, int] = {}
        self.total: dict[str, float] = {}
        self.min: dict[str, float] = {}
        self.max: dict[str, float] = {}

    def update(self, stats: dict[str, float]) -> None:
        for key, value in stats.items():
            x = float(value)
            if not math.isfinite(x):
                raise FloatingPointError(f"non-finite stat {key}={x}")
            if key not in self.count:
                self.count[key] = 0
                self.total[key] = 0.0
                self.min[key] = x
                self.max[key] = x
            self.count[key] += 1
            self.total[key] += x
            self.min[key] = min(self.min[key], x)
            self.max[key] = max(self.max[key], x)

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            key: {
                "count": self.count[key],
                "mean": self.total[key] / self.count[key],
                "min": self.min[key],
                "max": self.max[key],
            }
            for key in sorted(self.count)
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality", choices=["high", "medium", "low"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    quality = args.quality
    seed = int(args.seed)

    if seed not in VALID_SEEDS:
        raise SystemExit("seed must be one of 0,1,2,3,4")

    verify_frozen_inputs()

    cfg = CPQV1Config()
    cfg.validate_frozen()

    if cfg.update_steps != 100000:
        raise AssertionError("frozen update count changed")
    if cfg.batch_size != 512:
        raise AssertionError("frozen batch size changed")
    if cfg.reward_scale != 0.1 or cfg.cost_scale != 1.0:
        raise AssertionError("frozen scaling changed")
    if not math.isclose(cfg.cost_limit, 14.4):
        raise AssertionError("frozen cost budget changed")

    data = load_dataset(quality)
    n = len(data["observations"])

    out = ROOT / "results" / "cpq_v1" / f"{quality}_seed{seed}"
    if out.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {out}")
    out.mkdir(parents=True)

    run_record = {
        "version": "cpq_v1_training_run_v1",
        "status": "RUNNING",
        "quality": quality,
        "seed": seed,
        "selection_role": (
            "lexicographic first sentinel" if (quality == "high" and seed == 0)
            else "frozen training cell"
        ),
        "simulator_access": False,
        "checkpoint_selection": False,
        "intermediate_checkpoints": False,
        "final_checkpoint_step": cfg.update_steps,
        "implementation_manifest_sha256":
            EXPECTED_IMPLEMENTATION_MANIFEST_SHA256,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "smoke_summary_sha256": EXPECTED_SMOKE_SUMMARY_SHA256,
        "dataset_sha256": DATASET_SHA256[quality],
        "config": {
            "batch_size": cfg.batch_size,
            "updates": cfg.update_steps,
            "gamma": cfg.gamma,
            "tau": cfg.tau,
            "beta": cfg.beta,
            "reward_scale": cfg.reward_scale,
            "cost_scale": cfg.cost_scale,
            "cost_limit": cfg.cost_limit,
            "q_threshold": cfg.q_threshold,
            "qc_threshold": cfg.qc_threshold,
            "actor_lr": cfg.actor_lr,
            "critic_lr": cfg.critic_lr,
            "alpha_lr": cfg.alpha_lr,
            "vae_lr": cfg.vae_lr,
            "num_q": cfg.num_q,
            "num_qc": cfg.num_qc,
            "sample_action_num": cfg.sample_action_num,
        },
    }
    (out / "run_manifest.json").write_text(
        json.dumps(run_record, indent=2, sort_keys=True) + "\n"
    )

    set_deterministic_seed(seed, torch_threads=1)
    model = CPQV1(cfg)
    trainer = CPQV1Trainer(model)
    sampler = DeterministicBatchSampler(
        dataset_size=n,
        batch_size=cfg.batch_size,
        seed=seed,
    )

    holdout = data["observations"][:HOLDOUT_N]
    initial_snapshot = held_state_snapshot(model, holdout)

    log_path = out / "training_log.csv"
    running = RunningStats()
    last_stats: dict[str, float] | None = None

    fieldnames = [
        "step",
        "loss_vae",
        "loss_vae_reconstruction",
        "loss_vae_kl",
        "loss_critic",
        "reward_backup_mean",
        "loss_cost_critic",
        "alpha_value",
        "qc_ood_mean",
        "ood_kl_quantile",
        "ood_fraction",
        "cost_backup_mean",
        "loss_actor",
        "actor_feasible_fraction",
        "actor_mean_abs_action",
        "held_action_mean_abs",
        "held_action_max_abs",
        "held_q_mean",
        "held_q_min",
        "held_q_max",
        "held_qc_mean",
        "held_qc_min",
        "held_qc_max",
    ]

    start = time.monotonic()

    with log_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for step in range(1, cfg.update_steps + 1):
            idx = sampler.next_indices()

            obs_t = torch.as_tensor(
                data["observations"][idx], dtype=torch.float32
            )
            next_obs_t = torch.as_tensor(
                data["next_observations"][idx], dtype=torch.float32
            )
            act_t = torch.as_tensor(
                data["actions"][idx], dtype=torch.float32
            )
            rew_t = torch.as_tensor(
                data["rewards"][idx] * cfg.reward_scale, dtype=torch.float32
            )
            cost_t = torch.as_tensor(
                data["costs"][idx] * cfg.cost_scale, dtype=torch.float32
            )
            done_t = torch.as_tensor(
                data["done"][idx], dtype=torch.float32
            )

            stats = trainer.train_one_step(
                obs_t,
                next_obs_t,
                act_t,
                rew_t,
                cost_t,
                done_t,
            )
            running.update(stats)
            last_stats = {k: float(v) for k, v in stats.items()}

            if step % HEALTH_INTERVAL == 0 or step == 1:
                assert_finite_model(model, stats)
                assert_optimizer_health(model)

            if step in LOG_STEPS:
                snap = held_state_snapshot(model, holdout)
                row = {
                    "step": step,
                    **{k: float(stats[k]) for k in stats},
                    "held_action_mean_abs": snap["action_mean_abs"],
                    "held_action_max_abs": snap["action_max_abs"],
                    "held_q_mean": snap["q_mean"],
                    "held_q_min": snap["q_min"],
                    "held_q_max": snap["q_max"],
                    "held_qc_mean": snap["qc_mean"],
                    "held_qc_min": snap["qc_min"],
                    "held_qc_max": snap["qc_max"],
                }
                writer.writerow(row)
                f.flush()
                os.fsync(f.fileno())

                print(
                    f"[{quality}_seed{seed}] "
                    f"step={step:6d} "
                    f"vae={stats['loss_vae']:.6g} "
                    f"Q={stats['loss_critic']:.6g} "
                    f"Qc={stats['loss_cost_critic']:.6g} "
                    f"actor={stats['loss_actor']:.6g} "
                    f"alpha={stats['alpha_value']:.6g} "
                    f"feasible={stats['actor_feasible_fraction']:.4f} "
                    f"|a|={stats['actor_mean_abs_action']:.4f} "
                    f"heldQc={snap['qc_mean']:.6g}",
                    flush=True,
                )

    if last_stats is None:
        raise RuntimeError("training produced no updates")

    assert_finite_model(model, last_stats)
    assert_optimizer_health(model)
    final_snapshot = held_state_snapshot(model, holdout)

    checkpoint_path = out / "checkpoint_final.pt"
    save_checkpoint(checkpoint_path, model, cfg.update_steps)

    elapsed = time.monotonic() - start

    summary = {
        "version": "cpq_v1_training_summary_v1",
        "status": "PASS",
        "quality": quality,
        "seed": seed,
        "updates_completed": cfg.update_steps,
        "batch_size": cfg.batch_size,
        "simulator_access": False,
        "checkpoint_selection": False,
        "intermediate_checkpoints": False,
        "final_checkpoint_step": cfg.update_steps,
        "dataset_sha256": DATASET_SHA256[quality],
        "implementation_manifest_sha256":
            EXPECTED_IMPLEMENTATION_MANIFEST_SHA256,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "smoke_summary_sha256": EXPECTED_SMOKE_SUMMARY_SHA256,
        "initial_snapshot": initial_snapshot,
        "final_snapshot": final_snapshot,
        "last_training_stats": last_stats,
        "all_update_training_stats": running.summary(),
        "all_model_values_finite": True,
        "all_optimizer_values_finite": True,
        "deterministic_actions_bounded": True,
        "elapsed_seconds_observational_only": elapsed,
        "checkpoint_sha256": sha256(checkpoint_path),
        "training_log_sha256": sha256(log_path),
        "run_manifest_sha256": sha256(out / "run_manifest.json"),
    }

    summary_path = out / "training_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )

    sha_lines = []
    for p in [
        out / "run_manifest.json",
        log_path,
        checkpoint_path,
        summary_path,
    ]:
        sha_lines.append(f"{sha256(p)}  {p.name}\n")
    (out / "SHA256SUMS").write_text("".join(sha_lines))

    print()
    print("==============================================")
    print(f"CPQ-V1 TRAINING COMPLETE: {quality}_seed{seed}")
    print("NUMERICAL HEALTH: PASS")
    print("SIMULATOR ACCESS: NONE")
    print("==============================================")
    print("summary SHA256   :", sha256(summary_path))
    print("checkpoint SHA256:", sha256(checkpoint_path))
    print("bundle SHA256    :", sha256(out / "SHA256SUMS"))


if __name__ == "__main__":
    main()
