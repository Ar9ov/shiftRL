#!/usr/bin/env python3
"""
CCAC-HVAC V3-P: normalized-BC alpha sweep.

All branches start from the exact same 2000-step BC-warmstarted actor and
use the V3-O normalized ongoing-BC actor objective.

Only TD3+BC-style alpha differs:
    alpha = 2.5  (V3-O control)
    alpha = 1.0
    alpha = 0.5
    alpha = 0.25

Lower alpha reduces the scaled RL contribution relative to the behavior-
cloning term. This is a short actor-support mechanism sweep, not final
training and not an environment-performance selection.

Pinned dependencies:
- V3-M kernel SHA256
- V3-O kernel SHA256

Held fixed:
- cost critic lr = 1e-4
- reward critic lr = 1e-3
- actor lr = 1e-4
- cost scale = 1/288
- gamma_c = 1
- reference hard-min generated-OOD cost objective
- frozen CVAE/classifier
- same BC-warmstarted actor state at RL step 0
- same fresh optimizers at RL start
- matched RNG and sampled batches
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch

import run_ccac_v3m_cost_lr_actor_pilot as v3m
import run_ccac_v3o_ongoing_bc_actor_pilot as v3o


ROOT = Path(__file__).resolve().parents[1]
V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"
V3O_PATH = Path(__file__).resolve().parent / "run_ccac_v3o_ongoing_bc_actor_pilot.py"

OUT = ROOT / "results/ccac_v3p_normbc_alpha_sweep_v1"
REPORT = OUT / "sweep_report.json"
LOG = OUT / "sweep_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"

EXPECTED_V3M_SHA256 = (
    "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
)
EXPECTED_V3O_SHA256 = (
    "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
)

SEED = 0
BATCH = 512
RL_STEPS = 500
AUDIT_N = 4096
RL_LOG_STEPS = {0, 1, 5, 10, 25, 50, 100, 200, 300, 400, 500}

BC_STEPS = 2000
BC_LR = 1e-4
COST_CRITIC_LR = 1e-4

BRANCHES = (
    ("alpha_2p5_control", 2.5),
    ("alpha_1p0", 1.0),
    ("alpha_0p5", 0.5),
    ("alpha_0p25", 0.25),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-P NORMALIZED-BC ALPHA SWEEP")
    print("=" * 88)

    if not V3M_PATH.exists() or sha256(V3M_PATH) != EXPECTED_V3M_SHA256:
        raise SystemExit("Pinned V3-M kernel missing or SHA256 mismatch.")
    if not V3O_PATH.exists() or sha256(V3O_PATH) != EXPECTED_V3O_SHA256:
        raise SystemExit("Pinned V3-O kernel missing or SHA256 mismatch.")

    if OUT.exists():
        raise SystemExit(
            f"Refusing to overwrite existing output directory: {OUT}"
        )

    if sha256(v3m.DATA) != v3m.EXPECTED_DATA:
        raise SystemExit("dataset SHA256 mismatch")
    if sha256(v3m.PROTOCOL) != v3m.EXPECTED_PROTOCOL:
        raise SystemExit("protocol SHA256 mismatch")
    if sha256(v3m.GEN) != v3m.EXPECTED_GEN:
        raise SystemExit("generator SHA256 mismatch")

    OUT.mkdir(parents=True)

    torch.set_num_threads(max(1, min(torch.get_num_threads(), 8)))

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = v3m.load_ccac_dataset(v3m.DATA)

    obs = torch.as_tensor(ds.observations, dtype=torch.float32)
    next_obs = torch.as_tensor(ds.next_observations, dtype=torch.float32)
    act = torch.as_tensor(ds.actions, dtype=torch.float32)
    reward = torch.as_tensor(
        ds.rewards * v3m.REWARD_SCALE,
        dtype=torch.float32,
    )
    cost = torch.as_tensor(
        ds.costs * v3m.COST_SCALE,
        dtype=torch.float32,
    )
    kappa = torch.as_tensor(
        ds.cost_thresholds * v3m.COST_SCALE,
        dtype=torch.float32,
    )
    next_kappa = torch.as_tensor(
        ds.next_cost_thresholds * v3m.COST_SCALE,
        dtype=torch.float32,
    )
    done = torch.as_tensor(ds.done, dtype=torch.float32)

    audit_idx = torch.arange(
        min(AUDIT_N, ds.n_transitions),
        dtype=torch.long,
    )
    audit_obs = obs[audit_idx]
    audit_act = act[audit_idx]
    audit_kappa = kappa[audit_idx]

    # Shared initial model and shared BC warm-start.
    warm = v3m.build_model(ds)
    v3m.load_frozen_generator(warm)
    warm.setup_optimizers(
        actor_lr=v3m.ACTOR_LR,
        critic_lr=v3m.REWARD_CRITIC_LR,
        vae_lr=v3m.VAE_LR,
    )
    warm.train()
    v3m.refreeze_generator(warm)

    base_rng = v3m.get_rng_state()

    # Make V3-O's logger write into this experiment directory.
    original_bc_log = v3o.BC_LOG
    original_bc_steps = v3o.BC_STEPS
    original_bc_lr = v3o.BC_LR
    original_bc_log_steps = v3o.BC_LOG_STEPS

    v3o.BC_LOG = BC_LOG
    v3o.BC_STEPS = BC_STEPS
    v3o.BC_LR = BC_LR
    v3o.BC_LOG_STEPS = {0, 1, 100, 500, 1000, 2000}

    if BC_LOG.exists():
        BC_LOG.unlink()

    bc_records = v3o.bc_warmstart(
        warm,
        obs,
        act,
        kappa,
        audit_obs,
        audit_act,
        audit_kappa,
    )

    # Restore module globals unrelated to the actor objective.
    v3o.BC_LOG = original_bc_log
    v3o.BC_STEPS = original_bc_steps
    v3o.BC_LR = original_bc_lr
    v3o.BC_LOG_STEPS = original_bc_log_steps

    warm_state = copy.deepcopy(warm.state_dict())

    report = {
        "version": "ccac_v3p_normbc_alpha_sweep_v1",
        "scientific_role": "short normalized-BC support-strength sweep",
        "v3m_kernel_sha256": sha256(V3M_PATH),
        "v3o_kernel_sha256": sha256(V3O_PATH),
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "seed": SEED,
        "bc_steps": BC_STEPS,
        "bc_lr": BC_LR,
        "rl_steps": RL_STEPS,
        "batch_size": BATCH,
        "reward_scale": v3m.REWARD_SCALE,
        "cost_scale": v3m.COST_SCALE,
        "gamma_r": v3m.GAMMA_R,
        "gamma_c": v3m.GAMMA_C,
        "reward_critic_lr": v3m.REWARD_CRITIC_LR,
        "cost_critic_lr": COST_CRITIC_LR,
        "actor_lr": v3m.ACTOR_LR,
        "ood_aggregation": "hard_min_reference",
        "ood_weight": 1.0,
        "shared_bc_warmstart_records": bc_records,
        "branches": {},
    }

    if LOG.exists():
        LOG.unlink()

    started = time.time()

    for branch_name, alpha in BRANCHES:
        print("\n" + "-" * 88)
        print(f"BRANCH: {branch_name} alpha={alpha}")
        print("-" * 88)

        model = v3m.build_model(ds)
        v3m.load_frozen_generator(model)
        model.setup_optimizers(
            actor_lr=v3m.ACTOR_LR,
            critic_lr=v3m.REWARD_CRITIC_LR,
            vae_lr=v3m.VAE_LR,
        )
        model.load_state_dict(warm_state, strict=True)

        # Fresh optimizers for all RL-trained modules.
        model.actor_optim = torch.optim.Adam(
            model.actor.parameters(),
            lr=v3m.ACTOR_LR,
        )
        model.cost_critic_optim = torch.optim.Adam(
            model.cost_critic.parameters(),
            lr=COST_CRITIC_LR,
        )
        model.critic_optim = torch.optim.Adam(
            model.critic.parameters(),
            lr=v3m.REWARD_CRITIC_LR,
        )
        model.lagrangian_optim = torch.optim.Adam(
            list(model.qc_lag.parameters())
            + list(model.actor_lag.parameters()),
            lr=v3m.ACTOR_LR,
        )

        model.cost_critic_loss_cvae = MethodType(
            v3m.make_reference_min_cost_update(),
            model,
        )

        # V3-O objective reads TD3BC_ALPHA from its module global.
        v3o.TD3BC_ALPHA = alpha
        model.actor_loss = MethodType(
            v3o.make_normalized_bc_actor_update(),
            model,
        )

        v3m.set_rng_state(base_rng)

        model.train()
        v3m.refreeze_generator(model)

        batch_rng = np.random.RandomState(SEED + 101)

        trajectory = []
        stop = None

        initial = {
            "branch": branch_name,
            "alpha": alpha,
            "step": 0,
            **v3o.support_audit(
                model,
                audit_obs,
                audit_act,
                audit_kappa,
            ),
        }
        trajectory.append(initial)

        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(initial, sort_keys=True) + "\n")

        print(
            f"{0:4d} "
            f"|a|={initial['actor_mean_abs']:.4f} "
            f"sat={initial['actor_frac_abs_gt_0p99']:.3f} "
            f"Δbeh={initial['policy_behavior_mean_abs_diff']:.4f} "
            f"OODπ={initial['policy_classifier_ood_fraction']:.3f}"
        )

        for step in range(1, RL_STEPS + 1):
            ids = torch.as_tensor(
                batch_rng.choice(
                    ds.n_transitions,
                    size=BATCH,
                    replace=True,
                ),
                dtype=torch.long,
            )

            _, reward_stats = model.critic_loss_vanilla(
                obs[ids],
                next_obs[ids],
                act[ids],
                reward[ids],
                kappa[ids],
                next_kappa[ids],
                done[ids],
            )

            _, cost_stats = model.cost_critic_loss_cvae(
                obs[ids],
                next_obs[ids],
                act[ids],
                cost[ids],
                kappa[ids],
                next_kappa[ids],
                done[ids],
            )

            _, actor_stats = model.actor_loss(
                obs[ids],
                kappa[ids],
                act[ids],
            )

            model.sync_weight()

            if step in RL_LOG_STEPS:
                diag = v3o.support_audit(
                    model,
                    audit_obs,
                    audit_act,
                    audit_kappa,
                )

                rec = {
                    "branch": branch_name,
                    "alpha": alpha,
                    "step": step,
                    "reward_q_target_mean": float(
                        reward_stats["loss/qr"]
                    ),
                    "reward_critic_loss": float(
                        reward_stats["loss/critic_loss"]
                    ),
                    "cost_q_target_mean": float(
                        cost_stats["loss/qc"]
                    ),
                    "cost_critic_loss": float(
                        cost_stats["loss/cost_critic_loss"]
                    ),
                    "cost_dual_loss": float(
                        cost_stats["loss/loss_qc_lag"]
                    ),
                    "ood_fraction": float(
                        cost_stats["loss/ood_fraction"]
                    ),
                    "ood_q_mean": cost_stats[
                        "diag/ood_q_mean"
                    ],
                    **actor_stats,
                    **diag,
                }
                trajectory.append(rec)

                with LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, sort_keys=True) + "\n")

                print(
                    f"{step:4d} "
                    f"|a|={rec['actor_mean_abs']:.4f} "
                    f"sat={rec['actor_frac_abs_gt_0p99']:.3f} "
                    f"Δbeh={rec['policy_behavior_mean_abs_diff']:.4f} "
                    f"OODπ={rec['policy_classifier_ood_fraction']:.3f} "
                    f"Qpi-k={rec['cost_policy_minus_kappa_mean']:+.4g} "
                    f"BC={rec['diag/actor_bc_loss']:.4g} "
                    f"gBC/gRL={rec['diag/actor_bc_to_scaled_rl_grad_ratio']} "
                    f"cos={rec['diag/actor_scaled_rl_bc_grad_cosine']}"
                )

                required = [
                    rec["reward_q_target_mean"],
                    rec["reward_critic_loss"],
                    rec["cost_q_target_mean"],
                    rec["cost_critic_loss"],
                    rec["loss/actor_loss"],
                    rec["diag/actor_total_grad_l2"],
                    rec["diag/lambda_mean"],
                    rec["cost_policy_mean"],
                    rec["diag/actor_rl_scale"],
                    rec["diag/actor_bc_loss"],
                ]

                if not all(
                    math.isfinite(float(x))
                    for x in required
                ):
                    stop = {
                        "step": step,
                        "reason": "non-finite diagnostic",
                    }
                elif (
                    abs(rec["reward_q_target_mean"]) > 100.0
                    or rec["reward_critic_loss"] > 100.0
                ):
                    stop = {
                        "step": step,
                        "reason": "reward runaway guard",
                    }
                elif (
                    rec["actor_mean_abs"] > 0.95
                    or rec["actor_frac_abs_gt_0p99"] > 0.90
                ):
                    stop = {
                        "step": step,
                        "reason": "actor saturation guard",
                    }
                elif (
                    rec["cost_q_target_mean"] < 1e-12
                    and all(
                        x < -20.0
                        for x in rec[
                            "cost_behavior_raw_head_means"
                        ]
                    )
                ):
                    stop = {
                        "step": step,
                        "reason": "dead-softplus cost critic guard",
                    }

                if stop is not None:
                    print("STOP:", stop)
                    break

        report["branches"][branch_name] = {
            "alpha": alpha,
            "completed_steps": trajectory[-1]["step"],
            "stop": stop,
            "trajectory": trajectory,
            "last": trajectory[-1],
        }

    report["elapsed_seconds"] = time.time() - started

    REPORT.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print("V3-P SUMMARY")
    print("=" * 88)

    for branch_name, alpha in BRANCHES:
        b = report["branches"][branch_name]
        last = b["last"]
        print(
            branch_name,
            "alpha=",
            alpha,
            "completed=",
            b["completed_steps"],
            "stop=",
            b["stop"],
        )
        print(
            "  |a|=",
            last["actor_mean_abs"],
            "sat=",
            last["actor_frac_abs_gt_0p99"],
            "Δbeh=",
            last["policy_behavior_mean_abs_diff"],
            "OODπ=",
            last["policy_classifier_ood_fraction"],
            "Qpi-k=",
            last["cost_policy_minus_kappa_mean"],
        )
        if last["step"] > 0:
            print(
                "  BC=",
                last["diag/actor_bc_loss"],
                "gBC/gRL=",
                last["diag/actor_bc_to_scaled_rl_grad_ratio"],
                "cos=",
                last["diag/actor_scaled_rl_bc_grad_cosine"],
                "RL scale=",
                last["diag/actor_rl_scale"],
                "reward Q=",
                last["reward_q_target_mean"],
            )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-P SWEEP COMPLETE")


if __name__ == "__main__":
    main()
