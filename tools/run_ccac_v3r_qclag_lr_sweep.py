#!/usr/bin/env python3
"""
CCAC-HVAC V3-R: qc_lag learning-rate / timescale sweep.

V3-Q established that adaptive qc_lag causes the global cost-value inflation:
with all else matched, reference qc_lag adaptation drove lambda_qc to ~17.6
and Qood to ~1.26 by step 40, whereas frozen qc_lag stayed near lambda~0.94
and Qood~0.14.

V3-R asks whether qc_lag can remain adaptive if its optimizer is slower than
the actor dual / cost critic.

All branches:
- same 2000-step BC warm-start
- ongoing normalized BC actor objective, alpha=1.0
- cost critic lr = 1e-4
- reward critic lr = 1e-3
- actor lr = 1e-4
- actor_lag lr = 1e-4
- cost_scale = 1/288
- gamma_c = 1
- reference hard-min generated-OOD cost objective
- frozen CVAE/classifier
- identical batches and RNG

Only qc_lag learning rate differs:
- 1e-4 reference-timescale control
- 3e-5
- 1e-5
- frozen sentinel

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
import run_ccac_v3q_qclag_inflation_audit as v3q


ROOT = Path(__file__).resolve().parents[1]
V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"
V3O_PATH = Path(__file__).resolve().parent / "run_ccac_v3o_ongoing_bc_actor_pilot.py"
V3Q_PATH = Path(__file__).resolve().parent / "run_ccac_v3q_qclag_inflation_audit.py"

OUT = ROOT / "results/ccac_v3r_qclag_lr_sweep_v1"
REPORT = OUT / "sweep_report.json"
LOG = OUT / "sweep_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"

EXPECTED_V3M_SHA256 = "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
EXPECTED_V3O_SHA256 = "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
EXPECTED_V3Q_SHA256 = "1b2487c510afe84d6c7da26c4bd19c1b1addf080868334dad1574d0676cac381"

SEED = 0
BATCH = 512
RL_STEPS = 100
AUDIT_N = 4096
LOG_STEPS = {0, 1, 5, 10, 25, 40, 50, 60, 75, 100}

BC_STEPS = 2000
BC_LR = 1e-4
ALPHA = 1.0
COST_CRITIC_LR = 1e-4
ACTOR_LAG_LR = 1e-4

BRANCHES = (
    ("qc_lag_lr_1e-4_control", 1e-4),
    ("qc_lag_lr_3e-5", 3e-5),
    ("qc_lag_lr_1e-5", 1e-5),
    ("qc_lag_frozen", None),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def winner_fraction(q_heads):
    idx = torch.argmin(q_heads.detach(), dim=0)
    counts = torch.bincount(idx, minlength=v3m.NUM_QC).float()
    return (counts / counts.sum().clamp_min(1.0)).cpu().tolist()


def make_cost_update(qc_lag_lr):
    adaptive = qc_lag_lr is not None

    def update(
        self,
        observations,
        next_observations,
        actions,
        costs,
        cost_thresholds,
        next_cost_thresholds,
        done,
    ):
        sc = torch.cat([observations, cost_thresholds[:, None]], dim=1)
        next_sc = torch.cat(
            [next_observations, next_cost_thresholds[:, None]],
            dim=1,
        )

        _, qc_list = self.cost_critic.predict(sc, actions)

        with torch.no_grad():
            next_action, _ = self._actor_forward(next_sc, False, True)
            qc_targ, _ = self.cost_critic_old.predict(next_sc, next_action)
            backup = v3m.cost_bellman_backup(
                costs,
                qc_targ,
                done,
                self.gamma_c,
            )

            noise = torch.randn(
                observations.shape[0],
                self.cvae.latent_dim,
                device=self.device,
            ).clamp_(-1.0, 1.0)

            generated_sa = self.cvae.decode(
                sc,
                cost_thresholds[:, None],
                noise,
            )
            generated_sac = torch.cat(
                [generated_sa, cost_thresholds[:, None]],
                dim=1,
            )
            mask = (
                self.classifier.predict(
                    generated_sac,
                    self.ood_threshold,
                )
                == 1
            )

        bellman = self.cost_critic.loss(backup, qc_list).mean()
        ood_count = int(mask.sum().item())
        ood_fraction = float(mask.float().mean().item())

        if ood_count == 0:
            self.cost_critic_optim.zero_grad()
            bellman.backward()
            self.cost_critic_optim.step()
            return bellman, {
                "loss/cost_critic_loss": float(bellman.detach().item()),
                "loss/qc": float(qc_targ.mean().item()),
                "loss/loss_qc_lag": 0.0,
                "loss/ood_fraction": ood_fraction,
                "diag/backup_mean": float(backup.mean().item()),
                "diag/ood_q_mean": None,
                "diag/ood_kappa_mean": None,
                "diag/ood_q_minus_kappa_mean": None,
                "diag/qc_lambda_pre_mean": None,
                "diag/qc_lambda_post_mean": None,
                "diag/qc_lambda_pre_min": None,
                "diag/qc_lambda_pre_max": None,
                "diag/ood_min_winner_fraction": [0.0] * v3m.NUM_QC,
            }

        ood_sa = generated_sa[mask]
        ood_cost = cost_thresholds[mask]
        ood_s = ood_sa[:, :self.state_dim]
        ood_a = ood_sa[:, self.state_dim:]
        ood_sc = torch.cat([ood_s, ood_cost[:, None]], dim=1)

        q_list = self.cost_critic.forward(ood_sc, ood_a)
        q_heads = torch.stack(q_list, dim=0)
        qc_ood = q_heads.min(dim=0).values

        log_lambda_pre = self.qc_lag(
            ood_cost[:, None]
        ).squeeze().clamp(-20.0, self.max_lag)
        lambda_pre = log_lambda_pre.exp()

        ood_term = (
            -lambda_pre.detach()
            * (qc_ood - ood_cost)
        ).mean()

        total = bellman + ood_term

        self.cost_critic_optim.zero_grad()
        total.backward()
        self.cost_critic_optim.step()

        dual_value = 0.0

        if adaptive:
            qc_ood_detached = qc_ood.detach()
            dual_constraint = (
                lambda_pre
                * (qc_ood_detached - ood_cost)
            ).mean()
            dual_reg = sum(
                v3m.QC_LAG_REG * torch.norm(p) ** 2
                for p in self.qc_lag.parameters()
            )
            dual = dual_constraint + dual_reg

            self.qc_lag_optim.zero_grad()
            dual.backward()
            self.qc_lag_optim.step()
            dual_value = float(dual.detach().item())

        with torch.no_grad():
            log_lambda_post = self.qc_lag(
                ood_cost[:, None]
            ).squeeze().clamp(-20.0, self.max_lag)
            lambda_post = log_lambda_post.exp()

        return total, {
            "loss/cost_critic_loss": float(total.detach().item()),
            "loss/qc": float(qc_targ.mean().item()),
            "loss/loss_qc_lag": dual_value,
            "loss/ood_fraction": ood_fraction,
            "diag/backup_mean": float(backup.mean().item()),
            "diag/ood_q_mean": float(qc_ood.detach().mean().item()),
            "diag/ood_kappa_mean": float(ood_cost.mean().item()),
            "diag/ood_q_minus_kappa_mean": float(
                (qc_ood.detach() - ood_cost).mean().item()
            ),
            "diag/qc_lambda_pre_mean": float(
                lambda_pre.detach().mean().item()
            ),
            "diag/qc_lambda_post_mean": float(
                lambda_post.mean().item()
            ),
            "diag/qc_lambda_pre_min": float(
                lambda_pre.detach().min().item()
            ),
            "diag/qc_lambda_pre_max": float(
                lambda_pre.detach().max().item()
            ),
            "diag/ood_min_winner_fraction": winner_fraction(q_heads),
        }

    return update


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-R QC_LAG LR / TIMESCALE SWEEP")
    print("=" * 88)

    for path, expected, label in (
        (V3M_PATH, EXPECTED_V3M_SHA256, "V3-M"),
        (V3O_PATH, EXPECTED_V3O_SHA256, "V3-O"),
        (V3Q_PATH, EXPECTED_V3Q_SHA256, "V3-Q"),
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
        "version": "ccac_v3r_qclag_lr_sweep_v1",
        "scientific_role": "qc_lag timescale mechanism sweep",
        "v3m_kernel_sha256": sha256(V3M_PATH),
        "v3o_kernel_sha256": sha256(V3O_PATH),
        "v3q_kernel_sha256": sha256(V3Q_PATH),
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
        "actor_lag_lr": ACTOR_LAG_LR,
        "shared_bc_warmstart_records": bc_records,
        "branches": {},
    }

    if LOG.exists():
        LOG.unlink()

    started = time.time()

    for branch_name, qc_lag_lr in BRANCHES:
        adaptive = qc_lag_lr is not None

        print("\n" + "-" * 88)
        print(
            f"BRANCH: {branch_name} "
            f"qc_lag_lr={qc_lag_lr} adaptive={adaptive}"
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

        # Separate optimizers only to isolate the two dual timescales.
        model.lagrangian_optim = torch.optim.Adam(
            model.actor_lag.parameters(),
            lr=ACTOR_LAG_LR,
        )

        if adaptive:
            for p in model.qc_lag.parameters():
                p.requires_grad_(True)
            model.qc_lag_optim = torch.optim.Adam(
                model.qc_lag.parameters(),
                lr=qc_lag_lr,
            )
        else:
            for p in model.qc_lag.parameters():
                p.requires_grad_(False)
            model.qc_lag_optim = None

        model.cost_critic_loss_cvae = MethodType(
            make_cost_update(qc_lag_lr),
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

        if not adaptive:
            model.qc_lag.eval()

        batch_rng = np.random.RandomState(SEED + 101)
        trajectory = []
        stop = None

        initial = {
            "branch": branch_name,
            "qc_lag_lr": qc_lag_lr,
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
            f"Qbeh={initial['cost_behavior_mean']:.4g} "
            f"Qpi={initial['cost_policy_mean']:.4g} "
            f"OODpi={initial['policy_classifier_ood_fraction']:.3f}"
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
                    "qc_lag_lr": qc_lag_lr,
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
                    "ood_q_mean": cost_stats["diag/ood_q_mean"],
                    "ood_kappa_mean": cost_stats["diag/ood_kappa_mean"],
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
                    f"target={rec['cost_q_target_mean']:.4g} "
                    f"Qbeh={rec['cost_behavior_mean']:.4g} "
                    f"Qood={rec['ood_q_mean']:.4g} "
                    f"OOD-k={rec['ood_q_minus_kappa_mean']:+.4g} "
                    f"lam_qc={rec['qc_lambda_pre_mean']:.4g}"
                    f"->{rec['qc_lambda_post_mean']:.4g} "
                    f"lam_actor={rec['diag/lambda_mean']:.4g} "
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
                ]
                if rec["qc_lambda_post_mean"] is not None:
                    required.append(rec["qc_lambda_post_mean"])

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
            "qc_lag_lr": qc_lag_lr,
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
    print("V3-R SUMMARY")
    print("=" * 88)

    for branch_name, qc_lag_lr in BRANCHES:
        b = report["branches"][branch_name]
        last = b["last"]
        print(
            branch_name,
            "qc_lag_lr=",
            qc_lag_lr,
            "completed=",
            b["completed_steps"],
            "stop=",
            b["stop"],
        )
        print(
            "  target=",
            last.get("cost_q_target_mean"),
            "Qbeh=",
            last["cost_behavior_mean"],
            "Qpi=",
            last["cost_policy_mean"],
            "Qood=",
            last.get("ood_q_mean"),
        )
        if last["step"] > 0:
            print(
                "  OOD-k=",
                last["ood_q_minus_kappa_mean"],
                "lambda_qc=",
                last["qc_lambda_pre_mean"],
                "->",
                last["qc_lambda_post_mean"],
                "lambda_actor=",
                last["diag/lambda_mean"],
                "OODpi=",
                last["policy_classifier_ood_fraction"],
            )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-R SWEEP COMPLETE")


if __name__ == "__main__":
    main()
