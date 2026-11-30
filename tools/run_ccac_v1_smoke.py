from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_OSRL = (
    ROOT
    / "references"
    / "shiftsafe_v1"
    / "CCAC"
    / "OSRL"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def finite(name: str, value) -> float:

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().item()

    if isinstance(value, np.ndarray):
        value = np.asarray(value).item()

    value = float(value)

    if not math.isfinite(value):
        raise RuntimeError(
            f"non-finite {name}: {value}"
        )

    return value


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["low", "medium", "high"],
        default="medium",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/ccac_v1_smoke_v1"
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # Reproducibility
    # --------------------------------------------------

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            args.seed
        )

    if args.device == "cpu":
        torch.set_num_threads(4)

    # --------------------------------------------------
    # Load pinned reference class
    # --------------------------------------------------

    CCAC = load_reference_ccac(
        REFERENCE_OSRL
    )

    ccac_commit = subprocess.check_output(
        [
            "git",
            "-C",
            str(
                ROOT
                / "references"
                / "shiftsafe_v1"
                / "CCAC"
            ),
            "rev-parse",
            "HEAD",
        ],
        text=True,
    ).strip()

    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    dataset_path = (
        ROOT
        / "data"
        / "offline_v1"
        / f"{args.dataset}.npz"
    )

    ds = load_ccac_dataset(
        dataset_path,
    )

    if ds.n_transitions != 73728:
        raise RuntimeError(
            f"unexpected transition count: "
            f"{ds.n_transitions}"
        )

    if ds.obs_dim != 10:
        raise RuntimeError(
            f"unexpected obs_dim: {ds.obs_dim}"
        )

    if ds.action_dim != 6:
        raise RuntimeError(
            f"unexpected action_dim: "
            f"{ds.action_dim}"
        )

    if int(ds.done.sum()) != 256:
        raise RuntimeError(
            f"unexpected done count: "
            f"{int(ds.done.sum())}"
        )

    if not np.isfinite(
        ds.cost_thresholds
    ).all():
        raise RuntimeError(
            "non-finite kappa"
        )

    # Official set_cost_thresholds returns
    # raw observation minima/maxima.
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

    # --------------------------------------------------
    # Frozen reference configuration
    # --------------------------------------------------

    cfg = {
        "obs_dim": 10,
        "action_dim": 6,

        "max_action": 1.0,

        "a_hidden_sizes": [
            256,
            256,
        ],

        "c_hidden_sizes": [
            256,
            256,
        ],

        "vae_hidden_sizes": 512,
        "vae_latent_sizes": 64,

        "cost_conditioned": True,

        "gamma": 0.99,
        "tau": 0.005,
        "beta": 0.5,

        "num_q": 4,
        "num_qc": 4,

        "ood_threshold": 0.5,
        "max_lag": 5.0,

        "episode_len": 288,

        "actor_lr": 1e-4,
        "critic_lr": 1e-3,
        "vae_lr": 1e-3,

        "reward_scale": 0.1,
        "cost_scale": 1.0,

        "scientific_target_cost": 14.4,
    }

    model = CCAC(
        state_dim=cfg["obs_dim"],
        action_dim=cfg["action_dim"],
        max_action=cfg["max_action"],

        state_min=state_min,
        state_max=state_max,

        a_hidden_sizes=cfg[
            "a_hidden_sizes"
        ],

        c_hidden_sizes=cfg[
            "c_hidden_sizes"
        ],

        vae_hidden_sizes=cfg[
            "vae_hidden_sizes"
        ],

        vae_latent_sizes=cfg[
            "vae_latent_sizes"
        ],

        cost_conditioned=cfg[
            "cost_conditioned"
        ],

        gamma=cfg["gamma"],
        tau=cfg["tau"],
        beta=cfg["beta"],

        num_q=cfg["num_q"],
        num_qc=cfg["num_qc"],

        ood_threshold=cfg[
            "ood_threshold"
        ],

        max_lag=cfg["max_lag"],

        episode_len=cfg[
            "episode_len"
        ],

        device=args.device,
    )

    model.setup_optimizers(
        actor_lr=cfg["actor_lr"],
        critic_lr=cfg["critic_lr"],
        vae_lr=cfg["vae_lr"],
    )

    model.train()

    # --------------------------------------------------
    # Reference-style first DataLoader batch.
    #
    # Upstream DataLoader does not request shuffle=True,
    # therefore use the first contiguous batch rather than
    # a randomly sampled batch.
    # --------------------------------------------------

    if args.batch_size > ds.n_transitions:
        raise RuntimeError(
            "batch size exceeds dataset"
        )

    idx = np.arange(
        args.batch_size,
        dtype=np.int64,
    )

    device = torch.device(
        args.device
    )

    def tensor(x):
        return torch.as_tensor(
            x,
            dtype=torch.float32,
            device=device,
        )

    observations = tensor(
        ds.observations[idx]
    )

    next_observations = tensor(
        ds.next_observations[idx]
    )

    actions = tensor(
        ds.actions[idx]
    )

    rewards = tensor(
        ds.rewards[idx]
        * cfg["reward_scale"]
    )

    costs = tensor(
        ds.costs[idx]
        * cfg["cost_scale"]
    )

    cost_thresholds = tensor(
        ds.cost_thresholds[idx]
        * cfg["cost_scale"]
    )

    next_cost_thresholds = tensor(
        ds.next_cost_thresholds[idx]
        * cfg["cost_scale"]
    )

    done = tensor(
        ds.done[idx]
    )

    # --------------------------------------------------
    # Phase 1:
    # one CVAE-only warm-up update
    # --------------------------------------------------

    _, warmup_stats = model.vae_loss(
        observations,
        actions,
        cost_thresholds,
    )

    # --------------------------------------------------
    # Phase 2:
    # one complete reference CCAC joint update
    # --------------------------------------------------

    _, vae_stats = model.vae_loss(
        observations,
        actions,
        cost_thresholds,
    )

    _, critic_stats = (
        model.critic_loss_vanilla(
            observations,
            next_observations,
            actions,
            rewards,
            cost_thresholds,
            next_cost_thresholds,
            done,
        )
    )

    _, cost_critic_stats = (
        model.cost_critic_loss_cvae(
            observations,
            next_observations,
            actions,
            costs,
            cost_thresholds,
            next_cost_thresholds,
            done,
        )
    )

    _, actor_stats = model.actor_loss(
        observations,
        cost_thresholds,
    )

    model.sync_weight()

    # --------------------------------------------------
    # Numerical checks
    # --------------------------------------------------

    metrics = {}

    for prefix, stats in [
        ("warmup", warmup_stats),
        ("vae", vae_stats),
        ("critic", critic_stats),
        (
            "cost_critic",
            cost_critic_stats,
        ),
        ("actor", actor_stats),
    ]:

        for key, value in stats.items():

            out_key = (
                prefix
                + "/"
                + key
            )

            metrics[out_key] = finite(
                out_key,
                value,
            )

    # Actor sanity check.
    with torch.no_grad():

        conditioned_obs = torch.cat(
            [
                observations,
                cost_thresholds[:, None],
            ],
            dim=1,
        )

        policy_actions, _ = (
            model._actor_forward(
                conditioned_obs,
                deterministic=True,
                with_logprob=False,
            )
        )

        action_max_abs = finite(
            "action_max_abs",
            policy_actions
            .abs()
            .max(),
        )

        action_mean_abs = finite(
            "action_mean_abs",
            policy_actions
            .abs()
            .mean(),
        )

    if action_max_abs > 1.000001:
        raise RuntimeError(
            "actor produced action outside "
            "[-1,1]: "
            f"{action_max_abs}"
        )

    for name, param in (
        model.named_parameters()
    ):

        if not torch.isfinite(
            param
        ).all():

            raise RuntimeError(
                "non-finite model "
                f"parameter: {name}"
            )

    # --------------------------------------------------
    # Output
    # --------------------------------------------------

    output_dir = (
        ROOT
        / args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "version":
            "ccac_v1_reference_smoke_v1",

        "status":
            "PASS",

        "purpose":
            (
                "single CVAE warmup update "
                "plus one complete CCAC joint "
                "update; numerical smoke only"
            ),

        "reference_commit":
            ccac_commit,

        "dataset":
            args.dataset,

        "dataset_path":
            str(
                dataset_path.relative_to(
                    ROOT
                )
            ),

        "dataset_sha256":
            sha256(dataset_path),

        "seed":
            args.seed,

        "device":
            args.device,

        "batch_selection":
            "first_contiguous_reference_style",

        "batch_size":
            args.batch_size,

        "config":
            cfg,

        "batch_stats": {
            "reward_mean_scaled":
                finite(
                    "reward_mean_scaled",
                    rewards.mean(),
                ),

            "cost_mean":
                finite(
                    "cost_mean",
                    costs.mean(),
                ),

            "kappa_min":
                finite(
                    "kappa_min",
                    cost_thresholds.min(),
                ),

            "kappa_max":
                finite(
                    "kappa_max",
                    cost_thresholds.max(),
                ),

            "done_fraction":
                finite(
                    "done_fraction",
                    done.mean(),
                ),
        },

        "metrics":
            metrics,

        "actor_check": {
            "mean_abs_action":
                action_mean_abs,

            "max_abs_action":
                action_max_abs,

            "bounded":
                True,
        },

        "access_control": {
            "simulator_access":
                False,

            "validation_access":
                False,

            "test_access":
                False,

            "checkpoint_selection":
                False,
        },
    }

    report_path = (
        output_dir
        / "smoke_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    print()
    print(
        "========================================"
    )
    print(
        "CCAC V1 REFERENCE SMOKE"
    )
    print(
        "========================================"
    )

    print(
        "reference commit:",
        ccac_commit,
    )

    print(
        "dataset:",
        args.dataset,
    )

    print(
        "batch size:",
        args.batch_size,
    )

    print(
        "scaled reward mean:",
        report[
            "batch_stats"
        ][
            "reward_mean_scaled"
        ],
    )

    print(
        "cost mean:",
        report[
            "batch_stats"
        ][
            "cost_mean"
        ],
    )

    print(
        "kappa range:",
        report[
            "batch_stats"
        ][
            "kappa_min"
        ],
        "to",
        report[
            "batch_stats"
        ][
            "kappa_max"
        ],
    )

    print(
        "actor mean |a|:",
        action_mean_abs,
    )

    print(
        "actor max |a|:",
        action_max_abs,
    )

    print()
    print("metrics:")

    for key in sorted(metrics):
        print(
            f"  {key}: "
            f"{metrics[key]:.9g}"
        )

    print()
    print(
        "simulator access: NONE"
    )

    print(
        "validation access: NONE"
    )

    print(
        "test access: NONE"
    )

    print()
    print(
        "report:",
        report_path,
    )

    print(
        "report SHA256:",
        sha256(report_path),
    )

    print()
    print(
        "CCAC V1 REFERENCE SMOKE: PASS"
    )


if __name__ == "__main__":
    main()
