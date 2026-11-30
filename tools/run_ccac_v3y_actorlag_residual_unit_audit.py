#!/usr/bin/env python3
"""
CCAC-HVAC V3-Y: actor_lag residual-unit audit.

V3-X established that the actor itself must use the source-unit cost residual:
    r_source = (Qc_scaled - kappa_scaled) / s
with s = 1/288.

Official CCAC uses the SAME residual in the actor-side dual:
    actor:      -Qr + lambda * r
    actor_lag:  -lambda * r_detached + 0.01 ||theta||^2

V3-Y holds the actor objective fixed at the V3-X source-unit correction and
isolates only the residual units used by actor_lag.

Branches
--------
1) frozen_actor_lag_sentinel
   - actor uses source-unit residual (x288)
   - actor_lag frozen

2) adaptive_scaled_dual_residual_control
   - actor uses source-unit residual (x288)
   - actor_lag update incorrectly uses scaled residual (x1)

3) adaptive_source_dual_residual_treatment
   - actor uses source-unit residual (x288)
   - actor_lag update uses source-unit residual (x288)

Held fixed
----------
- qc_lag frozen
- cost-critic OOD weight = s = 1/288 (validated by V3-V)
- actor_lag regularizer = source 0.01
- actor_lag lr = source actor_lr = 1e-4 in adaptive branches
- shared 2000-step BC warm-start
- ongoing normalized-BC actor objective alpha=1.0
- cost critic lr=1e-4
- reward critic lr=1e-3
- actor lr=1e-4
- gamma_c=1
- matched RNG/batches

500-step mechanism audit only.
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
import torch.nn.functional as F

import run_ccac_v3m_cost_lr_actor_pilot as v3m
import run_ccac_v3o_ongoing_bc_actor_pilot as v3o
import run_ccac_v3u_cost_drift_source_audit as v3u
import run_ccac_v3v_scale_consistent_ood_weight as v3v
import run_ccac_v3x_actor_safety_unit_audit as v3x

ROOT = Path(__file__).resolve().parents[1]

V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"
V3O_PATH = Path(__file__).resolve().parent / "run_ccac_v3o_ongoing_bc_actor_pilot.py"
V3U_PATH = Path(__file__).resolve().parent / "run_ccac_v3u_cost_drift_source_audit.py"
V3V_PATH = Path(__file__).resolve().parent / "run_ccac_v3v_scale_consistent_ood_weight.py"
V3X_PATH = Path(__file__).resolve().parent / "run_ccac_v3x_actor_safety_unit_audit.py"

OUT = ROOT / "results/ccac_v3y_actorlag_residual_unit_audit_v1"
REPORT = OUT / "audit_report.json"
LOG = OUT / "audit_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"

EXPECTED_V3M_SHA256 = "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
EXPECTED_V3O_SHA256 = "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
EXPECTED_V3U_SHA256 = "57825564c2742dfe62eebd82a535f707d398e09965b049356cea63ea1de80e13"
EXPECTED_V3V_SHA256 = "97d2806f4157a0d90ae4428becbaacd732696d7b05f6bb3bc80633341b425ad9"
EXPECTED_V3X_SHA256 = "9de7343c50cee250fcc03a2f5eabdf879c1c73c03a34659c3423c10ba00089ff"

SEED = 0
BATCH = 512
STEPS = 500
AUDIT_N = 4096
LOG_STEPS = {0,1,5,10,25,50,75,100,150,200,300,400,500}

BC_STEPS = 2000
ALPHA = 1.0

S = 1.0 / 288.0
SOURCE_RESIDUAL_SCALE = 1.0 / S
OOD_WEIGHT = S

COST_CRITIC_LR = 1e-4
ACTOR_LAG_LR = 1e-4
ACTOR_LAG_REG = 0.01
EPS = 1e-8

BRANCHES = (
    ("frozen_actor_lag_sentinel", False, None),
    ("adaptive_scaled_dual_residual_control", True, 1.0),
    ("adaptive_source_dual_residual_treatment", True, SOURCE_RESIDUAL_SCALE),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def grad_l2(grads):
    total = 0.0
    for g in grads:
        if g is not None:
            total += float((g.detach() ** 2).sum().item())
    return total ** 0.5


def grad_cosine(grads_a, grads_b):
    dot = 0.0
    na = 0.0
    nb = 0.0
    for ga, gb in zip(grads_a, grads_b):
        if ga is None or gb is None:
            continue
        a = ga.detach().reshape(-1)
        b = gb.detach().reshape(-1)
        dot += float((a * b).sum().item())
        na += float((a * a).sum().item())
        nb += float((b * b).sum().item())
    if na <= 0.0 or nb <= 0.0:
        return None
    return dot / ((na ** 0.5) * (nb ** 0.5))


def make_actor_update(adaptive_lag: bool, dual_residual_scale):
    """
    Actor ALWAYS uses source-unit residual (x288).
    Only actor_lag update residual units differ by branch.
    """
    def actor_loss(
        self,
        observations,
        cost_thresholds,
        behavior_actions,
    ):
        for p in self.critic.parameters():
            p.requires_grad_(False)
        for p in self.cost_critic.parameters():
            p.requires_grad_(False)

        sc = torch.cat(
            [observations, cost_thresholds[:, None]],
            dim=1,
        )

        actions, _ = self._actor_forward(
            sc,
            False,
            True,
        )

        qr_pi, _ = self.critic.predict(sc, actions)
        qc_pi, _ = self.cost_critic.predict(sc, actions)
        qc_pi_detach = qc_pi.detach()

        # Keep the lag-network input unchanged across branches so this audit
        # isolates residual units only.
        log_lambda = self.actor_lag(
            cost_thresholds[:, None]
        ).squeeze().clamp(-20.0, self.max_lag)

        lambda_pre = log_lambda.exp()
        lambda_actor = lambda_pre.detach()

        residual_scaled = qc_pi - cost_thresholds
        residual_source = SOURCE_RESIDUAL_SCALE * residual_scaled

        reward_per = -qr_pi
        safety_per = lambda_actor * residual_source
        ccac_per = reward_per + safety_per

        rl_scale = (
            ALPHA
            / (
                ccac_per.detach().abs().mean()
                + EPS
            )
        )

        scaled_rl_obj = rl_scale * ccac_per.mean()

        pi_det, _ = self.actor(
            sc,
            deterministic=True,
            with_logprob=False,
        )
        bc_loss = F.mse_loss(
            pi_det,
            behavior_actions,
        )

        total_actor = scaled_rl_obj + bc_loss

        params = tuple(self.actor.parameters())

        reward_obj = reward_per.mean()
        safety_obj = safety_per.mean()

        reward_grads = torch.autograd.grad(
            reward_obj,
            params,
            retain_graph=True,
            allow_unused=True,
        )
        safety_grads = torch.autograd.grad(
            safety_obj,
            params,
            retain_graph=True,
            allow_unused=True,
        )
        scaled_rl_grads = torch.autograd.grad(
            scaled_rl_obj,
            params,
            retain_graph=True,
            allow_unused=True,
        )
        bc_grads = torch.autograd.grad(
            bc_loss,
            params,
            retain_graph=True,
            allow_unused=True,
        )

        reward_grad = grad_l2(reward_grads)
        safety_grad = grad_l2(safety_grads)
        scaled_rl_grad = grad_l2(scaled_rl_grads)
        bc_grad = grad_l2(bc_grads)

        self.actor_optim.zero_grad()
        total_actor.backward()
        total_grad = v3m.grad_l2(
            self.actor.parameters()
        )
        self.actor_optim.step()

        dual_constraint_value = 0.0
        dual_reg_value = 0.0
        dual_total_value = 0.0

        if adaptive_lag:
            residual_dual = (
                dual_residual_scale
                * (
                    qc_pi_detach
                    - cost_thresholds
                )
            )

            dual_constraint = (
                -lambda_pre
                * residual_dual
            ).mean()

            dual_reg = sum(
                ACTOR_LAG_REG
                * torch.norm(p) ** 2
                for p in self.actor_lag.parameters()
            )

            dual_total = dual_constraint + dual_reg

            self.actor_lag_optim.zero_grad()
            dual_total.backward()
            self.actor_lag_optim.step()

            dual_constraint_value = float(
                dual_constraint.detach().item()
            )
            dual_reg_value = float(
                dual_reg.detach().item()
            )
            dual_total_value = float(
                dual_total.detach().item()
            )

        with torch.no_grad():
            lambda_post = self.actor_lag(
                cost_thresholds[:, None]
            ).squeeze().clamp(
                -20.0,
                self.max_lag,
            ).exp()

        for p in self.critic.parameters():
            p.requires_grad_(True)
        for p in self.cost_critic.parameters():
            p.requires_grad_(True)

        stats = {
            "loss/actor_loss": float(
                total_actor.detach().item()
            ),
            "loss/loss_actor_lag": dual_total_value,
            "diag/actor_reward_objective": float(
                reward_obj.detach().item()
            ),
            "diag/actor_safety_objective": float(
                safety_obj.detach().item()
            ),
            "diag/actor_rl_scale": float(
                rl_scale.detach().item()
            ),
            "diag/actor_bc_loss": float(
                bc_loss.detach().item()
            ),
            "diag/actor_reward_grad_l2": reward_grad,
            "diag/actor_safety_grad_l2": safety_grad,
            "diag/actor_safety_to_reward_grad_ratio": (
                safety_grad / reward_grad
                if reward_grad > 0
                else None
            ),
            "diag/actor_reward_safety_grad_cosine": (
                grad_cosine(
                    reward_grads,
                    safety_grads,
                )
            ),
            "diag/actor_scaled_rl_grad_l2": scaled_rl_grad,
            "diag/actor_bc_grad_l2": bc_grad,
            "diag/actor_bc_to_scaled_rl_grad_ratio": (
                bc_grad / scaled_rl_grad
                if scaled_rl_grad > 0
                else None
            ),
            "diag/actor_scaled_rl_bc_grad_cosine": (
                grad_cosine(
                    scaled_rl_grads,
                    bc_grads,
                )
            ),
            "diag/actor_total_grad_l2": total_grad,
            "diag/qc_pi_mean": float(
                qc_pi_detach.mean().item()
            ),
            "diag/kappa_mean": float(
                cost_thresholds.mean().item()
            ),
            "diag/residual_scaled_units_mean": float(
                (
                    qc_pi_detach
                    - cost_thresholds
                ).mean().item()
            ),
            "diag/residual_source_units_mean": float(
                (
                    SOURCE_RESIDUAL_SCALE
                    * (
                        qc_pi_detach
                        - cost_thresholds
                    )
                ).mean().item()
            ),
            "diag/residual_positive_fraction": float(
                (
                    (
                        qc_pi_detach
                        - cost_thresholds
                    )
                    > 0
                ).float().mean().item()
            ),
            "diag/lambda_pre_mean": float(
                lambda_pre.detach().mean().item()
            ),
            "diag/lambda_post_mean": float(
                lambda_post.mean().item()
            ),
            "diag/actor_dual_residual_scale": (
                None
                if dual_residual_scale is None
                else float(dual_residual_scale)
            ),
            "diag/actor_dual_constraint": dual_constraint_value,
            "diag/actor_dual_reg": dual_reg_value,
        }

        return total_actor, stats

    return actor_loss


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-Y ACTOR_LAG RESIDUAL-UNIT AUDIT")
    print("=" * 88)

    for path, expected, label in (
        (V3M_PATH, EXPECTED_V3M_SHA256, "V3-M"),
        (V3O_PATH, EXPECTED_V3O_SHA256, "V3-O"),
        (V3U_PATH, EXPECTED_V3U_SHA256, "V3-U"),
        (V3V_PATH, EXPECTED_V3V_SHA256, "V3-V"),
        (V3X_PATH, EXPECTED_V3X_SHA256, "V3-X"),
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

    torch.set_num_threads(
        max(1, min(torch.get_num_threads(), 8))
    )
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = v3m.load_ccac_dataset(v3m.DATA)

    obs = torch.as_tensor(
        ds.observations,
        dtype=torch.float32,
    )
    next_obs = torch.as_tensor(
        ds.next_observations,
        dtype=torch.float32,
    )
    act = torch.as_tensor(
        ds.actions,
        dtype=torch.float32,
    )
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
    done = torch.as_tensor(
        ds.done,
        dtype=torch.float32,
    )

    next_behavior_action = torch.roll(
        act,
        shifts=-1,
        dims=0,
    ).clone()
    next_behavior_action[done > 0.5] = 0.0

    audit_idx = torch.arange(
        min(AUDIT_N, ds.n_transitions),
        dtype=torch.long,
    )

    audit_obs = obs[audit_idx]
    audit_next_obs = next_obs[audit_idx]
    audit_act = act[audit_idx]
    audit_cost = cost[audit_idx]
    audit_kappa = kappa[audit_idx]
    audit_next_kappa = next_kappa[audit_idx]
    audit_done = done[audit_idx]
    audit_next_behavior_action = (
        next_behavior_action[audit_idx]
    )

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
    old_bc_log_steps = v3o.BC_LOG_STEPS

    v3o.BC_LOG = BC_LOG
    v3o.BC_STEPS = BC_STEPS
    v3o.BC_LOG_STEPS = {0,1,100,500,1000,2000}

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
    v3o.BC_LOG_STEPS = old_bc_log_steps

    warm_state = copy.deepcopy(
        warm.state_dict()
    )

    report = {
        "version": "ccac_v3y_actorlag_residual_unit_audit_v1",
        "scientific_role": "actor_lag residual-unit consistency audit",
        "v3m_kernel_sha256": sha256(V3M_PATH),
        "v3o_kernel_sha256": sha256(V3O_PATH),
        "v3u_kernel_sha256": sha256(V3U_PATH),
        "v3v_kernel_sha256": sha256(V3V_PATH),
        "v3x_kernel_sha256": sha256(V3X_PATH),
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "seed": SEED,
        "steps": STEPS,
        "cost_scale_s": S,
        "actor_source_residual_scale": SOURCE_RESIDUAL_SCALE,
        "ood_weight": OOD_WEIGHT,
        "actor_lag_lr": ACTOR_LAG_LR,
        "actor_lag_reg": ACTOR_LAG_REG,
        "qc_lag_state": "frozen",
        "alpha": ALPHA,
        "branches": {},
        "shared_bc_warmstart_records": bc_records,
    }

    if LOG.exists():
        LOG.unlink()

    started = time.time()

    for (
        branch_name,
        adaptive_lag,
        dual_residual_scale,
    ) in BRANCHES:

        print("\n" + "-" * 88)
        print(
            f"BRANCH: {branch_name} "
            f"adaptive_lag={adaptive_lag} "
            f"dual_residual_scale={dual_residual_scale}"
        )
        print("-" * 88)

        model = v3m.build_model(ds)
        v3m.load_frozen_generator(model)
        model.setup_optimizers(
            actor_lr=v3m.ACTOR_LR,
            critic_lr=v3m.REWARD_CRITIC_LR,
            vae_lr=v3m.VAE_LR,
        )
        model.load_state_dict(
            warm_state,
            strict=True,
        )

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

        for p in model.qc_lag.parameters():
            p.requires_grad_(False)

        if adaptive_lag:
            for p in model.actor_lag.parameters():
                p.requires_grad_(True)
            model.actor_lag_optim = torch.optim.Adam(
                model.actor_lag.parameters(),
                lr=ACTOR_LAG_LR,
            )
        else:
            for p in model.actor_lag.parameters():
                p.requires_grad_(False)
            model.actor_lag_optim = None

        model.cost_critic_loss_cvae = MethodType(
            v3v.make_weighted_cost_update(
                OOD_WEIGHT
            ),
            model,
        )

        model.actor_loss = MethodType(
            make_actor_update(
                adaptive_lag,
                dual_residual_scale,
            ),
            model,
        )

        v3m.set_rng_state(base_rng)

        model.train()
        v3m.refreeze_generator(model)
        model.qc_lag.eval()

        if not adaptive_lag:
            model.actor_lag.eval()

        batch_rng = np.random.RandomState(
            SEED + 101
        )

        trajectory = []
        stop = None

        initial = {
            "branch": branch_name,
            "adaptive_lag": adaptive_lag,
            "dual_residual_scale": dual_residual_scale,
            "step": 0,
            **v3o.support_audit(
                model,
                audit_obs,
                audit_act,
                audit_kappa,
            ),
            **v3u.bellman_audit(
                model,
                audit_obs,
                audit_next_obs,
                audit_cost,
                audit_kappa,
                audit_next_kappa,
                audit_done,
                audit_next_behavior_action,
            ),
        }

        trajectory.append(initial)

        with LOG.open(
            "a",
            encoding="utf-8",
        ) as f:
            f.write(
                json.dumps(
                    initial,
                    sort_keys=True,
                )
                + "\n"
            )

        print(
            f"{0:4d} "
            f"Qbeh={initial['cost_behavior_mean']:.4g} "
            f"Qpi-k={initial['cost_policy_minus_kappa_mean']:+.4g} "
            f"OODpi={initial['policy_classifier_ood_fraction']:.3f}"
        )

        for step in range(1, STEPS + 1):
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
                rec = {
                    "branch": branch_name,
                    "adaptive_lag": adaptive_lag,
                    "dual_residual_scale": dual_residual_scale,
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
                    "ood_q_mean": cost_stats[
                        "diag/ood_q_mean"
                    ],
                    "ood_q_minus_kappa_mean": cost_stats[
                        "diag/ood_q_minus_kappa_mean"
                    ],
                    **actor_stats,
                    **v3o.support_audit(
                        model,
                        audit_obs,
                        audit_act,
                        audit_kappa,
                    ),
                    **v3u.bellman_audit(
                        model,
                        audit_obs,
                        audit_next_obs,
                        audit_cost,
                        audit_kappa,
                        audit_next_kappa,
                        audit_done,
                        audit_next_behavior_action,
                    ),
                }

                trajectory.append(rec)

                with LOG.open(
                    "a",
                    encoding="utf-8",
                ) as f:
                    f.write(
                        json.dumps(
                            rec,
                            sort_keys=True,
                        )
                        + "\n"
                    )

                print(
                    f"{step:4d} "
                    f"lam={rec['diag/lambda_pre_mean']:.4g}"
                    f"->{rec['diag/lambda_post_mean']:.4g} "
                    f"Qpi-k={rec['cost_policy_minus_kappa_mean']:+.4g} "
                    f"gS/gR={rec['diag/actor_safety_to_reward_grad_ratio']:.4g} "
                    f"Rpi={rec['reward_policy_mean']:.4g} "
                    f"Rbeh={rec['reward_behavior_mean']:.4g} "
                    f"OODpi={rec['policy_classifier_ood_fraction']:.3f} "
                    f"dBeh={rec['policy_behavior_mean_abs_diff']:.4f}"
                )

                required = [
                    rec["reward_q_target_mean"],
                    rec["reward_critic_loss"],
                    rec["cost_q_target_mean"],
                    rec["cost_critic_loss"],
                    rec["cost_behavior_mean"],
                    rec["cost_policy_mean"],
                    rec["diag/lambda_post_mean"],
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
            "adaptive_lag": adaptive_lag,
            "dual_residual_scale": dual_residual_scale,
            "completed_steps": trajectory[-1]["step"],
            "stop": stop,
            "trajectory": trajectory,
            "last": trajectory[-1],
        }

    report["elapsed_seconds"] = (
        time.time() - started
    )

    REPORT.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print("V3-Y SUMMARY")
    print("=" * 88)

    for (
        branch_name,
        adaptive_lag,
        dual_residual_scale,
    ) in BRANCHES:
        b = report["branches"][branch_name]
        x = b["last"]

        print(
            branch_name,
            "adaptive=",
            adaptive_lag,
            "dual_scale=",
            dual_residual_scale,
            "completed=",
            b["completed_steps"],
            "stop=",
            b["stop"],
        )

        print(
            "  Qbeh=",
            x["cost_behavior_mean"],
            "Qpi=",
            x["cost_policy_mean"],
            "Qpi-k=",
            x["cost_policy_minus_kappa_mean"],
            "Rbeh=",
            x["reward_behavior_mean"],
            "Rpi=",
            x["reward_policy_mean"],
        )

        if x["step"] > 0:
            print(
                "  lambda=",
                x["diag/lambda_pre_mean"],
                "->",
                x["diag/lambda_post_mean"],
                "dual_constraint=",
                x["diag/actor_dual_constraint"],
                "dual_reg=",
                x["diag/actor_dual_reg"],
                "safety/reward grad=",
                x["diag/actor_safety_to_reward_grad_ratio"],
            )

        print(
            "  OODpi=",
            x["policy_classifier_ood_fraction"],
            "dBeh=",
            x["policy_behavior_mean_abs_diff"],
            "|a|=",
            x["actor_mean_abs"],
            "sat=",
            x["actor_frac_abs_gt_0p99"],
        )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-Y AUDIT COMPLETE")


if __name__ == "__main__":
    main()
