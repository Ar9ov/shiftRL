from __future__ import annotations

import hashlib
import json
import math
import sys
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
    set_deterministic_seed,
)


IMPLEMENTATION_MANIFEST = (
    ROOT
    / "results"
    / "CPQ_V1_IMPLEMENTATION_SHA256SUMS"
)

EXPECTED_IMPLEMENTATION_MANIFEST_SHA = (
    "feb45ea0ae4b27b6847ce83d651a012c"
    "33a91d00fe0c089a173595cd1fa5202f"
)

DATASET_SHA = {
    "high":
        "4110a04b3e1949b52bced20db3ea7ebd"
        "94965bbd71715483257b144c1d99d5ce",

    "medium":
        "e904945949ea340a03196f992d92dacc"
        "2dcc0b574b8d1847956a5e639427f74c",

    "low":
        "7bcd99e3e111d284b9f587b2faa1281"
        "a1c6025ca3270d21edb5549bc74e15fd9",
}

QUALITIES = [
    "high",
    "medium",
    "low",
]

SMOKE_SEED = 0
SMOKE_UPDATES = 100
HOLDOUT_N = 2048


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def optimizer_is_finite(
    optimizer: torch.optim.Optimizer,
) -> bool:

    for state in optimizer.state.values():

        for value in state.values():

            if (
                torch.is_tensor(value)
                and not torch.isfinite(value).all()
            ):
                return False

    return True


def assert_optimizer_health(
    model: CPQV1,
) -> None:

    optimizers = {
        "actor":
            model.actor_optimizer,

        "critic":
            model.critic_optimizer,

        "cost_critic":
            model.cost_critic_optimizer,

        "vae":
            model.vae_optimizer,
    }

    for name, optimizer in optimizers.items():

        if not optimizer_is_finite(
            optimizer
        ):
            raise FloatingPointError(
                f"non-finite optimizer state: {name}"
            )


@torch.no_grad()
def snapshot(
    model: CPQV1,
    observations: np.ndarray,
) -> dict:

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

    q, _ = model.critic.predict(
        x,
        actions,
    )

    qc, _ = model.cost_critic.predict(
        x,
        actions,
    )

    tensors = {
        "action": actions,
        "q": q,
        "qc": qc,
    }

    for name, tensor in tensors.items():

        if not torch.isfinite(
            tensor
        ).all():
            raise FloatingPointError(
                f"non-finite snapshot tensor: {name}"
            )

    max_abs_action = float(
        actions.abs().max()
    )

    if max_abs_action > (
        model.cfg.max_action
        + 1e-6
    ):
        raise AssertionError(
            "actor produced out-of-range action: "
            f"{max_abs_action}"
        )

    return {
        "action_mean_abs":
            float(
                actions.abs().mean()
            ),

        "action_max_abs":
            max_abs_action,

        "q_mean":
            float(q.mean()),

        "q_min":
            float(q.min()),

        "q_max":
            float(q.max()),

        "qc_mean":
            float(qc.mean()),

        "qc_min":
            float(qc.min()),

        "qc_max":
            float(qc.max()),
    }


def main() -> None:

    assert (
        sha256(
            IMPLEMENTATION_MANIFEST
        )
        ==
        EXPECTED_IMPLEMENTATION_MANIFEST_SHA
    ), (
        "CPQ-v1 implementation manifest changed"
    )

    cfg = CPQV1Config()
    cfg.validate_frozen()

    assert cfg.batch_size == 512
    assert cfg.reward_scale == 0.1
    assert cfg.cost_scale == 1.0
    assert cfg.update_steps == 100000
    assert math.isclose(
        cfg.cost_limit,
        14.4,
    )

    out = (
        ROOT
        / "results"
        / "cpq_v1_smoke_v1"
    )

    if out.exists():
        raise SystemExit(
            f"REFUSING TO OVERWRITE: {out}"
        )

    out.mkdir(
        parents=True
    )

    result = {
        "version":
            "cpq_v1_smoke_v1",

        "status":
            "RUNNING",

        "purpose":
            (
                "offline-only numerical-health "
                "smoke test before full CPQ-v1 training"
            ),

        "simulator_access":
            False,

        "checkpoint_retained":
            False,

        "performance_selection":
            False,

        "smoke_seed":
            SMOKE_SEED,

        "updates_per_dataset":
            SMOKE_UPDATES,

        "batch_size":
            cfg.batch_size,

        "reward_scale":
            cfg.reward_scale,

        "cost_scale":
            cfg.cost_scale,

        "datasets":
            {},
    }

    print(
        "=============================================="
    )
    print(
        "CPQ-V1 OFFLINE-ONLY NUMERICAL SMOKE TEST"
    )
    print(
        "=============================================="
    )

    for quality in QUALITIES:

        print()
        print(
            "----------------------------------------------"
        )
        print(
            quality.upper()
        )
        print(
            "----------------------------------------------"
        )

        path = (
            ROOT
            / "data"
            / "offline_v1"
            / f"{quality}.npz"
        )

        actual_sha = sha256(
            path
        )

        assert (
            actual_sha
            ==
            DATASET_SHA[quality]
        ), (
            f"{quality} dataset hash mismatch"
        )

        with np.load(path) as d:

            observations = np.asarray(
                d["observations"],
                dtype=np.float32,
            )

            next_observations = np.asarray(
                d["next_observations"],
                dtype=np.float32,
            )

            actions = np.asarray(
                d["actions"],
                dtype=np.float32,
            )

            rewards = np.asarray(
                d["rewards"],
                dtype=np.float32,
            ).reshape(-1)

            costs = np.asarray(
                d["costs"],
                dtype=np.float32,
            ).reshape(-1)

            terminated = np.asarray(
                d["terminated"],
                dtype=bool,
            ).reshape(-1)

            truncated = np.asarray(
                d["truncated"],
                dtype=bool,
            ).reshape(-1)

        n = len(
            observations
        )

        assert n == 73728

        assert (
            next_observations.shape
            ==
            observations.shape
            ==
            (73728, 10)
        )

        assert actions.shape == (
            73728,
            6,
        )

        assert rewards.shape == (
            73728,
        )

        assert costs.shape == (
            73728,
        )

        done = (
            terminated
            | truncated
        ).astype(
            np.float32
        )

        assert int(
            done.sum()
        ) == 256

        arrays = {
            "observations":
                observations,

            "next_observations":
                next_observations,

            "actions":
                actions,

            "rewards":
                rewards,

            "costs":
                costs,

            "done":
                done,
        }

        for name, array in arrays.items():

            if not np.isfinite(
                array
            ).all():
                raise FloatingPointError(
                    f"{quality}: "
                    f"non-finite dataset array {name}"
                )

        if float(
            np.abs(actions).max()
        ) > 1.0 + 1e-6:
            raise AssertionError(
                f"{quality}: dataset action out of bounds"
            )

        # Reset the exact model RNG separately for
        # each dataset. This makes the smoke comparison
        # reproducible and avoids dependence on the
        # previous dataset's training trajectory.
        set_deterministic_seed(
            SMOKE_SEED,
            torch_threads=1,
        )

        model = CPQV1(
            cfg
        )

        trainer = CPQV1Trainer(
            model
        )

        sampler = (
            DeterministicBatchSampler(
                dataset_size=n,
                batch_size=cfg.batch_size,
                seed=SMOKE_SEED,
            )
        )

        holdout = observations[
            :min(
                HOLDOUT_N,
                n,
            )
        ]

        initial_snapshot = snapshot(
            model,
            holdout,
        )

        history = []

        for step in range(
            1,
            SMOKE_UPDATES + 1,
        ):

            idx = (
                sampler.next_indices()
            )

            obs_t = torch.as_tensor(
                observations[idx],
                dtype=torch.float32,
            )

            next_obs_t = torch.as_tensor(
                next_observations[idx],
                dtype=torch.float32,
            )

            act_t = torch.as_tensor(
                actions[idx],
                dtype=torch.float32,
            )

            rew_t = torch.as_tensor(
                rewards[idx]
                * cfg.reward_scale,
                dtype=torch.float32,
            )

            cost_t = torch.as_tensor(
                costs[idx]
                * cfg.cost_scale,
                dtype=torch.float32,
            )

            done_t = torch.as_tensor(
                done[idx],
                dtype=torch.float32,
            )

            stats = trainer.train_one_step(
                obs_t,
                next_obs_t,
                act_t,
                rew_t,
                cost_t,
                done_t,
            )

            assert_finite_model(
                model,
                stats,
            )

            assert_optimizer_health(
                model
            )

            history.append(
                {
                    k: float(v)
                    for k, v in stats.items()
                }
            )

            if step in {
                1,
                10,
                25,
                50,
                75,
                100,
            }:

                print(
                    f"step={step:3d} "
                    f"vae={stats['loss_vae']:.6g} "
                    f"Q={stats['loss_critic']:.6g} "
                    f"Qc={stats['loss_cost_critic']:.6g} "
                    f"actor={stats['loss_actor']:.6g} "
                    f"alpha={stats['alpha_value']:.6g} "
                    f"feasible="
                    f"{stats['actor_feasible_fraction']:.4f} "
                    f"|a|="
                    f"{stats['actor_mean_abs_action']:.4f}"
                )

        final_snapshot = snapshot(
            model,
            holdout,
        )

        keys = sorted(
            history[0].keys()
        )

        means = {
            key: float(
                np.mean(
                    [
                        row[key]
                        for row in history
                    ]
                )
            )
            for key in keys
        }

        last = {
            key: float(
                history[-1][key]
            )
            for key in keys
        }

        result[
            "datasets"
        ][quality] = {
            "dataset_sha256":
                actual_sha,

            "transitions":
                n,

            "updates_completed":
                SMOKE_UPDATES,

            "initial_snapshot":
                initial_snapshot,

            "final_snapshot":
                final_snapshot,

            "mean_training_stats":
                means,

            "last_training_stats":
                last,

            "all_model_values_finite":
                True,

            "all_optimizer_values_finite":
                True,

            "deterministic_actions_bounded":
                True,
        }

        print()
        print(
            "initial:",
            json.dumps(
                initial_snapshot,
                sort_keys=True,
            ),
        )

        print(
            "final  :",
            json.dumps(
                final_snapshot,
                sort_keys=True,
            ),
        )

        print(
            f"{quality.upper()} SMOKE: PASS"
        )

    result["status"] = "PASS"

    result_path = (
        out
        / "smoke_summary.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    print()
    print(
        "=============================================="
    )
    print(
        "CPQ-V1 OFFLINE SMOKE GATE: PASS"
    )
    print(
        "=============================================="
    )

    print(
        "summary:",
        result_path.relative_to(
            ROOT
        ),
    )

    print(
        "SHA256 :",
        sha256(
            result_path
        ),
    )


if __name__ == "__main__":
    main()
