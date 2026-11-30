#!/usr/bin/env python3
"""
CCAC-HVAC V3-S: actor_lag learning-rate / timescale sweep.

V3-R selected qc_lag_lr=1e-5 as the first adaptive cost-dual setting
that stayed close to the frozen qc_lag sentinel through 100 steps.

However, actor_lag still reached ~exp(5) by ~75-100 steps in every V3-R
branch. V3-S isolates that remaining dual timescale.

All branches:
- same 2000-step BC warm-start
- ongoing normalized BC actor objective, alpha=1.0
- cost critic lr = 1e-4
- qc_lag lr = 1e-5
- reward critic lr = 1e-3
- actor lr = 1e-4
- cost scale = 1/288
- gamma_c = 1
- reference hard-min generated-OOD cost objective
- frozen CVAE/classifier
- identical batches and RNG

Only actor_lag learning rate differs:
- 1e-4 reference-timescale control
- 3e-5
- 1e-5
- 0 sentinel (weights unchanged)

This is a 100-step mechanism audit, not final training.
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
import run_ccac_v3r_qclag_lr_sweep as v3r


ROOT = Path(__file__).resolve().parents[1]
V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"
V3O_PATH = Path(__file__).resolve().parent / "run_ccac_v3o_ongoing_bc_actor_pilot.py"
V3R_PATH = Path(__file__).resolve().parent / "run_ccac_v3r_qclag_lr_sweep.py"

OUT = ROOT / "results/ccac_v3s_actorlag_lr_sweep_v1"
REPORT = OUT / "sweep_report.json"
LOG = OUT / "sweep_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"

EXPECTED_V3M_SHA256 = "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
EXPECTED_V3O_SHA256 = "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
EXPECTED_V3R_SHA256 = "a1c5b547fb4230c0c8f1a8270811de5da8e0203ce41ab091741f733fccd95b84"

SEED = 0
BATCH = 512
RL_STEPS = 100
AUDIT_N = 4096
LOG_STEPS = {0, 1, 5, 10, 25, 40, 50, 60, 75, 100}

BC_STEPS = 2000
BC_LR = 1e-4
ALPHA = 1.0
COST_CRITIC_LR = 1e-4
QC_LAG_LR = 1e-5

BRANCHES = (
    ("actor_lag_lr_1e-4_control", 1e-4),
    ("actor_lag_lr_3e-5", 3e-5),
    ("actor_lag_lr_1e-5", 1e-5),
    ("actor_lag_lr_0_sentinel", 0.0),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-S ACTOR_LAG LR / TIMESCALE SWEEP")
    print("=" * 88)

    for path, expected, label in (
        (V3M_PATH, EXPECTED_V3M_SHA256, "V3-M"),
        (V3O_PATH, EXPECTED_V3O_SHA256, "V3-O"),
        (V3R_PATH, EXPECTED_V3R_SHA256, "V3-R"),
    ):
        if not path.exists() or sha256(path) != expected:
            raise SystemExit(
                f"Pinned {label} kernel missing or SHA256 mismatch: {path}"
            )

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

    # Shared BC warm-start.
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

    old_bc_log = v3o.BC_LOG
    old_bc_steps = v3o.BC_STEPS
    old_bc_lr = v3o.BC_LR
    old_bc_log_steps = v3o.BC_LOG_STEPS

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

    v3o.BC_LOG = old_bc_log
    v3o.BC_STEPS = old_bc_steps
    v3o.BC_LR = old_bc_lr
    v3o.BC_LOG_STEPS = old_bc_log_steps

    warm_state = copy.deepcopy(warm.state_dict())

    report = {
        "version": "ccac_v3s_actorlag_lr_sweep_v1",
        "scientific_role": "actor_lag timescale mechanism sweep",
        "v3m_kernel_sha256": sha256(V3M_PATH),
        "v3o_kernel_sha256": sha256(V3O_PATH),
        "v3r_kernel_sha256": sha256(V3R_PATH),
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "seed": SEED,
        "bc_steps": BC_STEPS,
        "alpha": ALPHA,
        "rl_steps": RL_STEPS,
        "batch_size": BATCH,
        "cost_scale": v3m.COST_SCALE,
        "gamma_c": v3m.GAMMA_C,
        "cost_critic_lr": COST_CRITIC_LR,
        "qc_lag_lr": QC_LAG_LR,
        "shared_bc_warmstart_records": bc_records,
        "branches": {},
    }

    if LOG.exists():
        LOG.unlink()

    started = time.time()

    for branch_name, actor_lag_lr in BRANCHES:
        print("\n" + "-" * 88)
        print(
            f"BRANCH: {branch_name} "
            f"actor_lag_lr={actor_lag_lr}"
        )
        print("-" * 88)

        model = v3m.build_model(ds)
        v3m.load_frozen_generator(model)
        model.setup_optimizers(
            actor_lr=v3m.ACTOR_LR,
            critic_lr=v3m.REWARD_CRITIC_LR,
            vae_lr=v3m.VAE_LR,
        )
        model.load_state_dict(warm_state, strict=True)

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

        # Separate dual optimizers to isolate their timescales.
        for p in model.qc_lag.parameters():
            p.requires_grad_(True)
        model.qc_lag_optim = torch.optim.Adam(
            model.qc_lag.parameters(),
            lr=QC_LAG_LR,
        )

        # lr=0 is a true update sentinel: gradients are computed but
        # actor_lag weights remain unchanged.
        for p in model.actor_lag.parameters():
            p.requires_grad_(True)
        model.lagrangian_optim = torch.optim.Adam(
            model.actor_lag.parameters(),
            lr=actor_lag_lr,
        )

        model.cost_critic_loss_cvae = MethodType(
            v3r.make_cost_update(QC_LAG_LR),
            model,
        )

        v3o.TD3BC_ALPHA = ALPHA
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
            "actor_lag_lr": actor_lag_lr,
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
            f"Δbeh={initial['policy_behavior_mean_abs_diff']:.4f} "
            f"OODpi={initial['policy_classifier_ood_fraction']:.3f} "
            f"Qbeh={initial['cost_behavior_mean']:.4g}"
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

            if step in LOG_STEPS:
                diag = v3o.support_audit(
                    model,
                    audit_obs,
                    audit_act,
                    audit_kappa,
                )

                rec = {
                    "branch": branch_name,
                    "actor_lag_lr": actor_lag_lr,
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
                    "ood_q_mean": cost_stats["diag/ood_q_mean"],
                    "ood_q_minus_kappa_mean": cost_stats[
                        "diag/ood_q_minus_kappa_mean"
                    ],
                    "qc_lambda_pre_mean": cost_stats[
                        "diag/qc_lambda_pre_mean"
                    ],
                    "qc_lambda_post_mean": cost_stats[
                        "diag/qc_lambda_post_mean"
                    ],
                    **actor_stats,
                    **diag,
                }

                trajectory.append(rec)

                with LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, sort_keys=True) + "\n")

                print(
                    f"{step:4d} "
                    f"Qtarget={rec['cost_q_target_mean']:.4g} "
                    f"Qbeh={rec['cost_behavior_mean']:.4g} "
                    f"Qpi-k={rec['cost_policy_minus_kappa_mean']:+.4g} "
                    f"lam_qc={rec['qc_lambda_post_mean']:.4g} "
                    f"lam_actor={rec['diag/lambda_mean']:.4g} "
                    f"RLscale={rec['diag/actor_rl_scale']:.4g} "
                    f"gBC/gRL={rec['diag/actor_bc_to_scaled_rl_grad_ratio']:.4g} "
                    f"OODpi={rec['policy_classifier_ood_fraction']:.3f}"
                )

                required = [
                    rec["reward_q_target_mean"],
                    rec["reward_critic_loss"],
                    rec["cost_q_target_mean"],
                    rec["cost_critic_loss"],
                    rec["cost_behavior_mean"],
                    rec["cost_policy_mean"],
                    rec["diag/lambda_mean"],
                    rec["diag/actor_rl_scale"],
                    rec["qc_lambda_post_mean"],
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
                    rec["cost_behavior_mean"] > 5.0
                    or rec["cost_policy_mean"] > 5.0
                ):
                    stop = {
                        "step": step,
                        "reason": "cost inflation guard",
                    }
                elif (
                    rec["actor_mean_abs"] > 0.95
                    or rec["actor_frac_abs_gt_0p99"] > 0.90
                ):
                    stop = {
                        "step": step,
                        "reason": "actor saturation guard",
                    }

                if stop is not None:
                    print("STOP:", stop)
                    break

        report["branches"][branch_name] = {
            "actor_lag_lr": actor_lag_lr,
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
    print("V3-S SUMMARY")
    print("=" * 88)

    for branch_name, actor_lag_lr in BRANCHES:
        b = report["branches"][branch_name]
        last = b["last"]

        print(
            branch_name,
            "actor_lag_lr=",
            actor_lag_lr,
            "completed=",
            b["completed_steps"],
            "stop=",
            b["stop"],
        )
        print(
            "  Qtarget=",
            last.get("cost_q_target_mean"),
            "Qbeh=",
            last["cost_behavior_mean"],
            "Qpi=",
            last["cost_policy_mean"],
            "Qpi-k=",
            last["cost_policy_minus_kappa_mean"],
        )
        if last["step"] > 0:
            print(
                "  lambda_qc=",
                last["qc_lambda_post_mean"],
                "lambda_actor=",
                last["diag/lambda_mean"],
                "RLscale=",
                last["diag/actor_rl_scale"],
                "gBC/gRL=",
                last["diag/actor_bc_to_scaled_rl_grad_ratio"],
                "OODpi=",
                last["policy_classifier_ood_fraction"],
                "dBeh=",
                last["policy_behavior_mean_abs_diff"],
            )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-S SWEEP COMPLETE")


if __name__ == "__main__":
    main()
