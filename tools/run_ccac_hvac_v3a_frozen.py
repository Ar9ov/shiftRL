from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac
from shiftsafe.ccac_hvac_v2 import adapt_ccac_signed_reward
from shiftsafe.ccac_hvac_v3 import adapt_ccac_separate_cost_gamma
from shiftsafe.ccac_hvac_v3a_bellman_only import adapt_ccac_cost_bellman_only


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_ROOT = (
    ROOT
    / "references"
    / "shiftsafe_v1"
    / "CCAC"
)

REFERENCE_OSRL = REFERENCE_ROOT / "OSRL"

BASE_PROTOCOL_PATH = (
    ROOT
    / "results"
    / "ccac_v1_protocol.json"
)

PROTOCOL_PATH = (
    ROOT
    / "results"
    / "ccac_hvac_v3a_protocol.json"
)

EXPECTED_BASE_PROTOCOL_SHA256 = (
    "56ff081c2543583af5419c1d9a7b0e8bd0872dbb159e7a58e595337e0f373d1c"
)

EXPECTED_V3A_PROTOCOL_SHA256 = (
    "8bcfe9177eb02ac486cb6e3afe952f6689657361a8137f3fb73f56b66f2f0d48"
)

VALID_QUALITIES = {
    "low",
    "medium",
    "high",
}

VALID_SEEDS = {
    0, 1, 2, 3, 4,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def atomic_torch_save(
    obj,
    path: Path,
) -> None:

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(
        obj,
        tmp,
    )

    tmp.replace(path)


def finite_float(
    name: str,
    value,
) -> float:

    if isinstance(value, torch.Tensor):
        value = (
            value
            .detach()
            .cpu()
            .item()
        )

    if isinstance(value, np.ndarray):
        value = np.asarray(
            value
        ).item()

    value = float(value)

    if not math.isfinite(value):
        raise RuntimeError(
            f"non-finite metric "
            f"{name}: {value}"
        )

    return value


class RunningStats:

    def __init__(self):
        self.sums = {}
        self.counts = {}

    def update(
        self,
        prefix: str,
        stats: dict,
    ) -> None:

        for key, value in stats.items():

            name = f"{prefix}/{key}"

            value = finite_float(
                name,
                value,
            )

            self.sums[name] = (
                self.sums.get(name, 0.0)
                + value
            )

            self.counts[name] = (
                self.counts.get(name, 0)
                + 1
            )

    def summary(self) -> dict:

        return {
            key:
                self.sums[key]
                / self.counts[key]
            for key in sorted(self.sums)
        }

    def reset(self):
        self.sums.clear()
        self.counts.clear()


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--quality",
        choices=sorted(
            VALID_QUALITIES
        ),
        required=True,
    )

    p.add_argument(
        "--seed",
        type=int,
        choices=sorted(
            VALID_SEEDS
        ),
        required=True,
    )

    p.add_argument(
        "--device",
        default="cpu",
    )

    p.add_argument(
        "--resume",
        action="store_true",
    )

    return p.parse_args()


def main():

    args = parse_args()

    quality = args.quality
    seed = int(args.seed)

    scientific_protocol = json.loads(
        PROTOCOL_PATH.read_text()
    )

    if sha256(PROTOCOL_PATH) != (
        EXPECTED_V3A_PROTOCOL_SHA256
    ):
        raise RuntimeError(
            "V3-A protocol hash changed"
        )

    if scientific_protocol["version"] != (
        "ccac_hvac_v3a_full_training_protocol_v1"
    ):
        raise RuntimeError(
            "unexpected V3-A protocol version"
        )

    if scientific_protocol["status"] != (
        "FROZEN_BEFORE_FULL_TRAINING"
    ):
        raise RuntimeError(
            "V3-A protocol is not frozen"
        )

    authorized = scientific_protocol[
        "training_matrix"
    ][
        "authorized_now"
    ]

    if authorized != [
        {
            "quality": "high",
            "seed": 0,
        }
    ]:
        raise RuntimeError(
            "V3-A authorized matrix changed"
        )

    if (
        quality != "high"
        or seed != 0
    ):
        raise SystemExit(
            "V3-A FULL TRAINING CURRENTLY AUTHORIZES "
            "ONLY: --quality high --seed 0"
        )

    if sha256(BASE_PROTOCOL_PATH) != (
        EXPECTED_BASE_PROTOCOL_SHA256
    ):
        raise RuntimeError(
            "base CCAC-V1 protocol hash changed"
        )

    protocol = json.loads(
        BASE_PROTOCOL_PATH.read_text()
    )

    if protocol["version"] != (
        "ccac_v1_protocol"
    ):
        raise RuntimeError(
            "unexpected base protocol version"
        )

    opt = protocol["optimization"]

    v3a_opt = scientific_protocol[
        "training"
    ]

    frozen_pairs = [
        (
            "batch_size",
            int(opt["batch_size"]),
            int(v3a_opt["batch_size"]),
        ),
        (
            "cvae_warmup_updates",
            int(opt["cvae_warmup_updates"]),
            int(v3a_opt["cvae_warmup_updates"]),
        ),
        (
            "joint_updates",
            int(opt["joint_ccac_updates"]),
            int(v3a_opt["joint_updates"]),
        ),
        (
            "reward_scale",
            float(opt["reward_scale"]),
            float(v3a_opt["reward_scale"]),
        ),
        (
            "cost_scale",
            float(opt["cost_scale"]),
            float(v3a_opt["cost_scale"]),
        ),
    ]

    for name, base_value, v3a_value in frozen_pairs:
        if not math.isclose(
            base_value,
            v3a_value,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                f"base/v3a protocol mismatch for {name}: "
                f"{base_value} vs {v3a_value}"
            )

    if not math.isclose(
        float(v3a_opt["gamma_r"]),
        0.99,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "frozen gamma_r changed"
        )

    if not math.isclose(
        float(v3a_opt["gamma_c"]),
        1.0,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "frozen gamma_c changed"
        )

    BATCH_SIZE = int(
        opt["batch_size"]
    )

    WARMUP_STEPS = int(
        opt["cvae_warmup_updates"]
    )

    JOINT_STEPS = int(
        opt["joint_ccac_updates"]
    )

    REWARD_SCALE = float(
        opt["reward_scale"]
    )

    COST_SCALE = float(
        opt["cost_scale"]
    )

    if BATCH_SIZE != 512:
        raise RuntimeError(
            "frozen batch size changed"
        )

    if WARMUP_STEPS != 200000:
        raise RuntimeError(
            "frozen warmup count changed"
        )

    if JOINT_STEPS != 200000:
        raise RuntimeError(
            "frozen joint count changed"
        )

    if not math.isclose(
        COST_SCALE,
        1.0 / 288.0,
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise RuntimeError(
            "frozen cost scale changed"
        )

    # ----------------------------------------------
    # Reproducibility
    # ----------------------------------------------

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )

    if args.device == "cpu":
        torch.set_num_threads(4)

    device = torch.device(
        args.device
    )

    # ----------------------------------------------
    # Input
    # ----------------------------------------------

    dataset_path = (
        ROOT
        / "data"
        / "offline_v1"
        / f"{quality}.npz"
    )

    ds = load_ccac_dataset(
        dataset_path
    )

    if ds.n_transitions != 73728:
        raise RuntimeError(
            "unexpected transition count"
        )

    if ds.obs_dim != 10:
        raise RuntimeError(
            "unexpected observation dimension"
        )

    if ds.action_dim != 6:
        raise RuntimeError(
            "unexpected action dimension"
        )

    if int(ds.done.sum()) != 256:
        raise RuntimeError(
            "unexpected episode count"
        )

    state_min = (
        ds.observations
        .min(axis=0)
        .astype(np.float32)
    )

    state_max = (
        ds.observations
        .max(axis=0)
        .astype(np.float32)
    )

    # ----------------------------------------------
    # Reference implementation
    # ----------------------------------------------

    commit = subprocess.check_output(
        [
            "git",
            "-C",
            str(REFERENCE_ROOT),
            "rev-parse",
            "HEAD",
        ],
        text=True,
    ).strip()

    expected_commit = (
        protocol[
            "algorithm"
        ][
            "reference_commit"
        ]
    )

    if commit != expected_commit:
        raise RuntimeError(
            "CCAC reference commit changed: "
            f"{commit}"
        )

    CCAC = load_reference_ccac(
        REFERENCE_OSRL
    )

    model = CCAC(
        state_dim=10,
        action_dim=6,
        max_action=1.0,

        state_min=state_min,
        state_max=state_max,

        a_hidden_sizes=[
            256,
            256,
        ],

        c_hidden_sizes=[
            256,
            256,
        ],

        vae_hidden_sizes=512,
        vae_latent_sizes=64,

        cost_conditioned=True,

        gamma=0.99,
        tau=0.005,
        beta=0.5,

        num_q=4,
        num_qc=4,

        ood_threshold=0.5,
        max_lag=5.0,

        episode_len=288,

        device=str(device),
    )

    # --------------------------------------------------
    # CCAC-HVAC V3-A audited adaptations.
    # Applied before optimizer construction.
    # --------------------------------------------------

    model = adapt_ccac_signed_reward(
        model
    )

    model = adapt_ccac_separate_cost_gamma(
        model,
        gamma_c=1.0,
    )

    model = adapt_ccac_cost_bellman_only(
        model
    )

    model.setup_optimizers(
        actor_lr=1e-4,
        critic_lr=1e-3,
        vae_lr=1e-3,
    )

    model.train()

    # ----------------------------------------------
    # Put immutable offline tensors on device once.
    # ----------------------------------------------

    observations = torch.as_tensor(
        ds.observations,
        dtype=torch.float32,
        device=device,
    )

    next_observations = torch.as_tensor(
        ds.next_observations,
        dtype=torch.float32,
        device=device,
    )

    actions = torch.as_tensor(
        ds.actions,
        dtype=torch.float32,
        device=device,
    )

    rewards = torch.as_tensor(
        ds.rewards * REWARD_SCALE,
        dtype=torch.float32,
        device=device,
    )

    costs = torch.as_tensor(
        ds.costs * COST_SCALE,
        dtype=torch.float32,
        device=device,
    )

    cost_thresholds = torch.as_tensor(
        ds.cost_thresholds
        * COST_SCALE,
        dtype=torch.float32,
        device=device,
    )

    next_cost_thresholds = (
        torch.as_tensor(
            ds.next_cost_thresholds
            * COST_SCALE,
            dtype=torch.float32,
            device=device,
        )
    )

    done = torch.as_tensor(
        ds.done,
        dtype=torch.float32,
        device=device,
    )

    # ----------------------------------------------
    # Output
    # ----------------------------------------------

    out = (
        ROOT
        / "results"
        / "ccac_hvac_v3a"
        / f"{quality}_seed{seed}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = (
        out / "run_manifest.json"
    )

    log_path = (
        out / "training_log.jsonl"
    )

    resume_path = (
        out / "resume_checkpoint.pt"
    )

    final_path = (
        out / "final_model.pt"
    )

    summary_path = (
        out / "training_summary.json"
    )

    if summary_path.exists():
        raise SystemExit(
            "RUN ALREADY COMPLETE: "
            f"{quality}_seed{seed}"
        )

    if (
        any(out.iterdir())
        and not args.resume
    ):
        raise SystemExit(
            "OUTPUT DIRECTORY IS NONEMPTY. "
            "Use --resume only for an "
            "intentional interrupted run: "
            f"{out}"
        )

    manifest = {
        "version":
            "ccac_hvac_v3a_training_run_v1",

        "algorithm":
            "CCAC-HVAC-V3A",

        "quality":
            quality,

        "seed":
            seed,

        "dataset":
            str(
                dataset_path.relative_to(
                    ROOT
                )
            ),

        "dataset_sha256":
            sha256(dataset_path),

        "protocol":
            str(
                PROTOCOL_PATH.relative_to(
                    ROOT
                )
            ),

        "protocol_sha256":
            sha256(PROTOCOL_PATH),

        "reference_commit":
            commit,

        "device":
            str(device),

        "config": {
            "batch_size":
                BATCH_SIZE,

            "warmup_updates":
                WARMUP_STEPS,

            "joint_updates":
                JOINT_STEPS,

            "reward_scale":
                REWARD_SCALE,

            "cost_scale":
                COST_SCALE,

            "raw_target_cost":
                14.4,

            "internal_target_cost":
                0.05,

            "gamma":
                0.99,

            "tau":
                0.005,

            "beta":
                0.5,

            "num_q":
                4,

            "num_qc":
                4,
        },

        "sampling":
            (
                "uniform transition sampling "
                "with replacement"
            ),

        "selection_policy":
            "fixed final endpoint only",

        "simulator_access":
            False,

        "validation_access":
            False,

        "test_access":
            False,
    }

    if not manifest_path.exists():
        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=2,
                sort_keys=True,
            ) + "\n"
        )

    # ----------------------------------------------
    # Sampling
    # ----------------------------------------------

    def sample_batch():

        # Distribution-equivalent to the reference
        # TransitionDataset's independent uniform
        # np.random.choice sampling.
        idx_np = np.random.choice(
            ds.n_transitions,
            size=BATCH_SIZE,
            replace=True,
        )

        idx = torch.as_tensor(
            idx_np,
            dtype=torch.long,
            device=device,
        )

        return (
            observations[idx],
            next_observations[idx],
            actions[idx],
            rewards[idx],
            costs[idx],
            cost_thresholds[idx],
            next_cost_thresholds[idx],
            done[idx],
        )

    # ----------------------------------------------
    # Resume-only checkpoint
    # ----------------------------------------------

    warmup_completed = 0
    joint_completed = 0

    def state_payload():

        state = {
            "version":
                "ccac_hvac_v3a_resume_v1",

            "quality":
                quality,

            "seed":
                seed,

            "protocol_sha256":
                sha256(PROTOCOL_PATH),

            "warmup_completed":
                warmup_completed,

            "joint_completed":
                joint_completed,

            "model_state":
                model.state_dict(),

            "actor_optim":
                model.actor_optim.state_dict(),

            "critic_optim":
                model.critic_optim.state_dict(),

            "cost_critic_optim":
                model.cost_critic_optim.state_dict(),

            "cvae_optim":
                model.cvae_optim.state_dict(),

            "classifier_optim":
                model.classifier_optim.state_dict(),

            "lagrangian_optim":
                model.lagrangian_optim.state_dict(),

            "python_rng":
                random.getstate(),

            "numpy_rng":
                np.random.get_state(),

            "torch_rng":
                torch.get_rng_state(),

            "checkpoint_role":
                (
                    "fault recovery only; "
                    "not eligible for "
                    "scientific selection"
                ),
        }

        if torch.cuda.is_available():
            state["cuda_rng"] = (
                torch.cuda.get_rng_state_all()
            )

        return state

    if args.resume:

        if not resume_path.is_file():
            raise SystemExit(
                "NO RESUME CHECKPOINT FOUND"
            )

        state = torch.load(
            resume_path,
            map_location=device,
            weights_only=False,
        )

        if state["quality"] != quality:
            raise RuntimeError(
                "resume quality mismatch"
            )

        if int(state["seed"]) != seed:
            raise RuntimeError(
                "resume seed mismatch"
            )

        if (
            state["protocol_sha256"]
            != sha256(PROTOCOL_PATH)
        ):
            raise RuntimeError(
                "resume protocol mismatch"
            )

        model.load_state_dict(
            state["model_state"]
        )

        model.actor_optim.load_state_dict(
            state["actor_optim"]
        )

        model.critic_optim.load_state_dict(
            state["critic_optim"]
        )

        model.cost_critic_optim.load_state_dict(
            state[
                "cost_critic_optim"
            ]
        )

        model.cvae_optim.load_state_dict(
            state["cvae_optim"]
        )

        model.classifier_optim.load_state_dict(
            state[
                "classifier_optim"
            ]
        )

        model.lagrangian_optim.load_state_dict(
            state[
                "lagrangian_optim"
            ]
        )

        warmup_completed = int(
            state["warmup_completed"]
        )

        joint_completed = int(
            state["joint_completed"]
        )

        random.setstate(
            state["python_rng"]
        )

        np.random.set_state(
            state["numpy_rng"]
        )

        torch.set_rng_state(
            state["torch_rng"]
        )

        if (
            torch.cuda.is_available()
            and "cuda_rng" in state
        ):
            torch.cuda.set_rng_state_all(
                state["cuda_rng"]
            )

        print(
            "RESUMED:",
            quality,
            seed,
            "warmup=",
            warmup_completed,
            "joint=",
            joint_completed,
        )

    # ----------------------------------------------
    # Logging
    # ----------------------------------------------

    LOG_EVERY = 1000
    RESUME_EVERY = 50000

    running = RunningStats()
    last_stats = {}

    def log(
        phase: str,
        step: int,
    ):

        nonlocal last_stats

        last_stats = running.summary()

        record = {
            "phase":
                phase,

            "step":
                step,

            "metrics":
                last_stats,
        }

        with log_path.open(
            "a",
            encoding="utf-8",
        ) as f:

            f.write(
                json.dumps(
                    record,
                    sort_keys=True,
                ) + "\n"
            )

        print(
            f"[{quality}_seed{seed}] "
            f"{phase} {step} "
            + " ".join(
                f"{k}={v:.6g}"
                for k, v
                in last_stats.items()
            )
        )

        running.reset()

    # ----------------------------------------------
    # Phase 1 — CVAE warm-up
    # ----------------------------------------------

    start_time = time.time()

    for step in range(
        warmup_completed + 1,
        WARMUP_STEPS + 1,
    ):

        (
            obs,
            _,
            act,
            _,
            _,
            kappa,
            _,
            _,
        ) = sample_batch()

        _, stats = model.vae_loss(
            obs,
            act,
            kappa,
        )

        running.update(
            "vae",
            stats,
        )

        warmup_completed = step

        if (
            step % LOG_EVERY == 0
            or step == WARMUP_STEPS
        ):
            log(
                "cvae_warmup",
                step,
            )

        if (
            step % RESUME_EVERY == 0
            or step == WARMUP_STEPS
        ):
            atomic_torch_save(
                state_payload(),
                resume_path,
            )

    # ----------------------------------------------
    # Phase 2 — joint CCAC
    # ----------------------------------------------

    running.reset()

    for step in range(
        joint_completed + 1,
        JOINT_STEPS + 1,
    ):

        (
            obs,
            next_obs,
            act,
            rew,
            cost,
            kappa,
            next_kappa,
            terminal,
        ) = sample_batch()

        _, vae_stats = (
            model.vae_loss(
                obs,
                act,
                kappa,
            )
        )

        _, critic_stats = (
            model.critic_loss_vanilla(
                obs,
                next_obs,
                act,
                rew,
                kappa,
                next_kappa,
                terminal,
            )
        )

        _, cost_stats = (
            model.cost_critic_loss_cvae(
                obs,
                next_obs,
                act,
                cost,
                kappa,
                next_kappa,
                terminal,
            )
        )

        _, actor_stats = (
            model.actor_loss(
                obs,
                kappa,
            )
        )

        model.sync_weight()

        running.update(
            "vae",
            vae_stats,
        )

        running.update(
            "critic",
            critic_stats,
        )

        running.update(
            "cost_critic",
            cost_stats,
        )

        running.update(
            "actor",
            actor_stats,
        )

        joint_completed = step

        if (
            step % LOG_EVERY == 0
            or step == JOINT_STEPS
        ):

            for name, param in (
                model.named_parameters()
            ):
                if not torch.isfinite(
                    param
                ).all():
                    raise RuntimeError(
                        "non-finite parameter: "
                        f"{name}"
                    )

            log(
                "joint_ccac",
                step,
            )

        if (
            step % RESUME_EVERY == 0
            or step == JOINT_STEPS
        ):
            atomic_torch_save(
                state_payload(),
                resume_path,
            )

    # ----------------------------------------------
    # Fixed final scientific endpoint
    # ----------------------------------------------

    model.eval()

    with torch.no_grad():

        n_check = min(
            512,
            ds.n_transitions,
        )

        check_obs = observations[
            :n_check
        ]

        target = torch.full(
            (n_check, 1),
            0.05,
            dtype=torch.float32,
            device=device,
        )

        conditioned = torch.cat(
            [
                check_obs,
                target,
            ],
            dim=1,
        )

        final_actions, _ = (
            model._actor_forward(
                conditioned,
                deterministic=True,
                with_logprob=False,
            )
        )

        action_max_abs = (
            final_actions
            .abs()
            .max()
            .item()
        )

        action_mean_abs = (
            final_actions
            .abs()
            .mean()
            .item()
        )

    if not math.isfinite(
        action_max_abs
    ):
        raise RuntimeError(
            "non-finite final action"
        )

    if action_max_abs > 1.000001:
        raise RuntimeError(
            "final actor violates "
            "action bound"
        )

    final_checkpoint = {
        "version":
            "ccac_hvac_v3a_final_model_v1",

        "quality":
            quality,

        "seed":
            seed,

        "reference_commit":
            commit,

        "protocol_sha256":
            sha256(PROTOCOL_PATH),

        "dataset_sha256":
            sha256(dataset_path),

        "warmup_updates":
            WARMUP_STEPS,

        "joint_updates":
            JOINT_STEPS,

        "model_state":
            model.state_dict(),

        "checkpoint_role":
            "fixed final scientific endpoint",
    }

    atomic_torch_save(
        final_checkpoint,
        final_path,
    )

    elapsed_seconds = (
        time.time() - start_time
    )

    summary = {
        "version":
            "ccac_hvac_v3a_training_summary_v1",

        "status":
            "COMPLETE",

        "quality":
            quality,

        "seed":
            seed,

        "warmup_updates_completed":
            warmup_completed,

        "joint_updates_completed":
            joint_completed,

        "batch_size":
            BATCH_SIZE,

        "reward_scale":
            REWARD_SCALE,

        "cost_scale":
            COST_SCALE,

        "raw_target_cost":
            14.4,

        "internal_target_cost":
            0.05,

        "selection":
            "fixed final endpoint only",

        "simulator_access":
            False,

        "validation_access":
            False,

        "test_access":
            False,

        "final_actor_mean_abs_action":
            float(
                action_mean_abs
            ),

        "final_actor_max_abs_action":
            float(
                action_max_abs
            ),

        "last_logged_metrics":
            last_stats,

        "elapsed_seconds":
            float(
                elapsed_seconds
            ),

        "training_log_sha256":
            sha256(log_path),

        "final_model_sha256":
            sha256(final_path),

        "run_manifest_sha256":
            sha256(manifest_path),

        "protocol_sha256":
            sha256(PROTOCOL_PATH),
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        ) + "\n"
    )

    print()
    print(
        "========================================"
    )
    print(
        "CCAC-HVAC-V3A TRAINING COMPLETE"
    )
    print(
        "========================================"
    )
    print(
        "run:",
        f"{quality}_seed{seed}",
    )
    print(
        "warmup:",
        warmup_completed,
    )
    print(
        "joint:",
        joint_completed,
    )
    print(
        "final actor max |a|:",
        action_max_abs,
    )
    print(
        "final model SHA256:",
        sha256(final_path),
    )
    print(
        "summary SHA256:",
        sha256(summary_path),
    )
    print()
    print(
        f"CCAC-HVAC-V3A TRAINING COMPLETE: "
        f"{quality}_seed{seed}"
    )


if __name__ == "__main__":
    main()
