#!/usr/bin/env python3
"""
CCAC-HVAC V3-O: ongoing behavior-support actor pilot.

Both branches start from the SAME 2000-step behavior-cloned actor.

Branch 1: warmstart_reference_control
    Reference CCAC actor objective during RL.

Branch 2: warmstart_normbc_treatment
    TD3+BC-inspired support regularization during RL:
        L_ccac_i = -Qr_i + lambda3_i * (Qc_i - kappa_i)
        scale = alpha / mean(abs(L_ccac_i)).detach()
        L_actor = scale * mean(L_ccac_i)
                  + MSE(pi_deterministic(s), a_behavior)
    alpha = 2.5.

Important:
- TD3+BC itself normalizes Q, not CCAC's combined safe objective.
- Applying its normalization to the full CCAC actor objective is an
  experimental adaptation used here to preserve the internal reward/safety
  balance while giving the BC term a scale-stable role.

Held fixed:
- cost critic lr = 1e-4 (V3-L selected)
- reward critic lr = 1e-3
- actor lr = 1e-4
- cost scale = 1/288
- gamma_c = 1
- reference hard-min generated-OOD cost regularizer
- reference actor/qc dual updates and 0.01 regularizers
- frozen exported CVAE/classifier
- identical BC-warmstarted actor state at RL step 0
- fresh actor optimizer after warmstart
- matched RNG and sampled RL batches

Short mechanism pilot only; no environment evaluation.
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


ROOT = Path(__file__).resolve().parents[1]
V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"

OUT = ROOT / "results/ccac_v3o_ongoing_bc_actor_pilot_v1"
REPORT = OUT / "pilot_report.json"
LOG = OUT / "pilot_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"

EXPECTED_V3M_SHA256 = (
    "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
)

SEED = 0
BATCH = 512
RL_STEPS = 500
AUDIT_N = 4096
RL_LOG_STEPS = {0, 1, 5, 10, 25, 50, 100, 200, 300, 400, 500}

BC_STEPS = 2000
BC_LR = 1e-4
BC_LOG_STEPS = {0, 1, 100, 500, 1000, 2000}

COST_CRITIC_LR = 1e-4
TD3BC_ALPHA = 2.5
EPS = 1e-6

BRANCHES = (
    ("warmstart_reference_control", "reference"),
    ("warmstart_normbc_treatment", "normalized_bc"),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def grad_l2_from_tensors(grads) -> float:
    total = 0.0
    found = False
    for g in grads:
        if g is None:
            continue
        found = True
        gd = g.detach().double()
        total += float(torch.sum(gd * gd).item())
    return math.sqrt(total) if found else 0.0


def grad_cosine(g1, g2):
    dot = 0.0
    n1 = 0.0
    n2 = 0.0
    found = False
    for a, b in zip(g1, g2):
        if a is None or b is None:
            continue
        found = True
        ad = a.detach().double().reshape(-1)
        bd = b.detach().double().reshape(-1)
        dot += float(torch.dot(ad, bd).item())
        n1 += float(torch.dot(ad, ad).item())
        n2 += float(torch.dot(bd, bd).item())
    if not found or n1 <= 0.0 or n2 <= 0.0:
        return None
    return dot / math.sqrt(n1 * n2)


@torch.no_grad()
def support_audit(model, obs, behavior_action, kappa):
    base = v3m.audit_model(
        model,
        obs,
        behavior_action,
        kappa,
    )

    sc = torch.cat([obs, kappa[:, None]], dim=1)
    policy_action, _ = model.actor(
        sc,
        deterministic=True,
        with_logprob=False,
    )

    behavior_sac = torch.cat(
        [obs, behavior_action, kappa[:, None]],
        dim=1,
    )
    policy_sac = torch.cat(
        [obs, policy_action, kappa[:, None]],
        dim=1,
    )

    behavior_ood = (
        model.classifier.predict(
            behavior_sac,
            v3m.OOD_THRESHOLD,
        )
        == 1
    )
    policy_ood = (
        model.classifier.predict(
            policy_sac,
            v3m.OOD_THRESHOLD,
        )
        == 1
    )

    base.update(
        {
            "behavior_classifier_ood_fraction": float(
                behavior_ood.float().mean().item()
            ),
            "policy_classifier_ood_fraction": float(
                policy_ood.float().mean().item()
            ),
        }
    )
    return base


def bc_warmstart(
    model,
    obs_all,
    act_all,
    kappa_all,
    audit_obs,
    audit_act,
    audit_kappa,
):
    optimizer = torch.optim.Adam(
        model.actor.parameters(),
        lr=BC_LR,
    )
    batch_rng = np.random.RandomState(SEED + 303)
    records = []

    def record(step, loss_value):
        rec = {
            "bc_step": step,
            "bc_loss": loss_value,
            **support_audit(
                model,
                audit_obs,
                audit_act,
                audit_kappa,
            ),
        }
        records.append(rec)
        with BC_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        print(
            "  BC",
            f"{step:4d}",
            f"loss={loss_value}",
            f"|a|={rec['actor_mean_abs']:.4f}",
            f"Δbeh={rec['policy_behavior_mean_abs_diff']:.4f}",
            f"OODπ={rec['policy_classifier_ood_fraction']:.3f}",
        )

    record(0, None)

    for step in range(1, BC_STEPS + 1):
        ids = torch.as_tensor(
            batch_rng.choice(
                obs_all.shape[0],
                size=BATCH,
                replace=True,
            ),
            dtype=torch.long,
        )

        sc = torch.cat(
            [obs_all[ids], kappa_all[ids, None]],
            dim=1,
        )
        pi_det, _ = model.actor(
            sc,
            deterministic=True,
            with_logprob=False,
        )

        loss = F.mse_loss(
            pi_det,
            act_all[ids],
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step in BC_LOG_STEPS:
            record(step, float(loss.detach().item()))

    model.actor_old.load_state_dict(
        model.actor.state_dict(),
        strict=True,
    )

    return records


def make_normalized_bc_actor_update():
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

        # Reference stochastic/reparameterized CCAC policy action.
        actions, _ = self._actor_forward(
            sc,
            False,
            True,
        )
        qr_pi, _ = self.critic.predict(
            sc,
            actions,
        )
        qc_pi, _ = self.cost_critic.predict(
            sc,
            actions,
        )
        qc_detached = qc_pi.detach()

        log_lambda = self.actor_lag(
            cost_thresholds[:, None]
        ).squeeze().clamp(
            -20.0,
            self.max_lag,
        )
        lambda3 = log_lambda.exp()
        lambda_detached = lambda3.detach()

        residual = qc_pi - cost_thresholds

        reward_per = -qr_pi
        safety_per = lambda_detached * residual
        ccac_per = reward_per + safety_per

        # TD3+BC-inspired scaling, experimentally applied to the full
        # CCAC actor objective rather than to Q alone.
        rl_scale = (
            TD3BC_ALPHA
            / (
                ccac_per.detach().abs().mean()
                + EPS
            )
        )
        scaled_rl_obj = (
            rl_scale * ccac_per.mean()
        )

        # Deterministic actor output is the behavior-support prediction.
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

        actor_params = tuple(
            self.actor.parameters()
        )

        raw_reward_obj = reward_per.mean()
        raw_safety_obj = safety_per.mean()
        raw_ccac_obj = ccac_per.mean()

        raw_ccac_grads = torch.autograd.grad(
            raw_ccac_obj,
            actor_params,
            retain_graph=True,
            allow_unused=True,
        )
        scaled_rl_grads = torch.autograd.grad(
            scaled_rl_obj,
            actor_params,
            retain_graph=True,
            allow_unused=True,
        )
        bc_grads = torch.autograd.grad(
            bc_loss,
            actor_params,
            retain_graph=True,
            allow_unused=True,
        )
        reward_grads = torch.autograd.grad(
            raw_reward_obj,
            actor_params,
            retain_graph=True,
            allow_unused=True,
        )
        safety_grads = torch.autograd.grad(
            raw_safety_obj,
            actor_params,
            retain_graph=True,
            allow_unused=True,
        )

        raw_ccac_grad = grad_l2_from_tensors(
            raw_ccac_grads
        )
        scaled_rl_grad = grad_l2_from_tensors(
            scaled_rl_grads
        )
        bc_grad = grad_l2_from_tensors(
            bc_grads
        )
        reward_grad = grad_l2_from_tensors(
            reward_grads
        )
        safety_grad = grad_l2_from_tensors(
            safety_grads
        )

        self.actor_optim.zero_grad()
        total_actor.backward()
        total_grad = v3m.grad_l2(
            self.actor.parameters()
        )
        self.actor_optim.step()

        dual_constraint = (
            -lambda3
            * (
                qc_detached
                - cost_thresholds
            )
        ).mean()

        dual_reg = sum(
            v3m.ACTOR_LAG_REG
            * torch.norm(p) ** 2
            for p in self.actor_lag.parameters()
        )
        dual = dual_constraint + dual_reg

        self.lagrangian_optim.zero_grad()
        dual.backward()
        self.lagrangian_optim.step()

        for p in self.critic.parameters():
            p.requires_grad_(True)
        for p in self.cost_critic.parameters():
            p.requires_grad_(True)

        with torch.no_grad():
            stats = {
                "loss/actor_loss": float(
                    total_actor.detach().item()
                ),
                "loss/loss_actor_lag": float(
                    dual.detach().item()
                ),
                "diag/actor_reward_objective": float(
                    raw_reward_obj.detach().item()
                ),
                "diag/actor_safety_objective": float(
                    raw_safety_obj.detach().item()
                ),
                "diag/actor_raw_ccac_objective": float(
                    raw_ccac_obj.detach().item()
                ),
                "diag/actor_rl_scale": float(
                    rl_scale.detach().item()
                ),
                "diag/actor_scaled_rl_objective": float(
                    scaled_rl_obj.detach().item()
                ),
                "diag/actor_bc_loss": float(
                    bc_loss.detach().item()
                ),
                "diag/actor_raw_ccac_grad_l2": raw_ccac_grad,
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
                "diag/actor_total_grad_l2": total_grad,
                "diag/qc_pi_mean": float(
                    qc_detached.mean().item()
                ),
                "diag/kappa_mean": float(
                    cost_thresholds.mean().item()
                ),
                "diag/residual_mean": float(
                    residual.detach().mean().item()
                ),
                "diag/residual_positive_fraction": float(
                    (
                        residual.detach() > 0
                    ).float().mean().item()
                ),
                "diag/lambda_mean": float(
                    lambda3.detach().mean().item()
                ),
            }

        return total_actor, stats

    return actor_loss


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-O ONGOING-BC ACTOR PILOT")
    print("=" * 88)

    if not V3M_PATH.exists():
        raise SystemExit(
            f"Required V3-M kernel missing: {V3M_PATH}"
        )
    if sha256(V3M_PATH) != EXPECTED_V3M_SHA256:
        raise SystemExit(
            "V3-M kernel SHA256 mismatch."
        )

    if OUT.exists():
        raise SystemExit(
            f"Refusing to overwrite existing pilot directory: {OUT}"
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

    audit_idx = torch.arange(
        min(AUDIT_N, ds.n_transitions),
        dtype=torch.long,
    )
    audit_obs = obs[audit_idx]
    audit_act = act[audit_idx]
    audit_kappa = kappa[audit_idx]

    # Build and behavior-clone ONCE so both RL branches receive the exact
    # same actor initialization.
    warm = v3m.build_model(ds)
    v3m.load_frozen_generator(warm)
    warm.setup_optimizers(
        actor_lr=v3m.ACTOR_LR,
        critic_lr=v3m.REWARD_CRITIC_LR,
        vae_lr=v3m.VAE_LR,
    )
    warm.train()
    v3m.refreeze_generator(warm)

    initial_rng = v3m.get_rng_state()

    bc_records = bc_warmstart(
        warm,
        obs,
        act,
        kappa,
        audit_obs,
        audit_act,
        audit_kappa,
    )

    warm_state = copy.deepcopy(
        warm.state_dict()
    )

    # RL randomness is reset identically for each branch.
    rl_rng_state = initial_rng

    report = {
        "version": "ccac_v3o_ongoing_bc_actor_pilot_v1",
        "scientific_role": "paired ongoing behavior-support mechanism pilot",
        "v3m_kernel_sha256": sha256(V3M_PATH),
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "seed": SEED,
        "bc_steps": BC_STEPS,
        "bc_lr": BC_LR,
        "td3bc_alpha": TD3BC_ALPHA,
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
        "generator_classifier_frozen": True,
        "shared_bc_warmstart_records": bc_records,
        "branches": {},
    }

    if LOG.exists():
        LOG.unlink()

    started = time.time()

    for branch_name, actor_mode in BRANCHES:
        print("\n" + "-" * 88)
        print(
            f"BRANCH: {branch_name} "
            f"actor_mode={actor_mode}"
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

        # Fresh optimizers for RL after shared warm-start.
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

        if actor_mode == "reference":
            model.actor_loss = MethodType(
                v3m.make_actor_update(),
                model,
            )
        else:
            model.actor_loss = MethodType(
                make_normalized_bc_actor_update(),
                model,
            )

        v3m.set_rng_state(rl_rng_state)

        model.train()
        v3m.refreeze_generator(model)

        batch_rng = np.random.RandomState(
            SEED + 101
        )

        trajectory = []
        stop = None

        initial = {
            "branch": branch_name,
            "actor_mode": actor_mode,
            "step": 0,
            **support_audit(
                model,
                audit_obs,
                audit_act,
                audit_kappa,
            ),
        }
        trajectory.append(initial)

        with LOG.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(initial, sort_keys=True)
                + "\n"
            )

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

            if actor_mode == "reference":
                _, actor_stats = model.actor_loss(
                    obs[ids],
                    kappa[ids],
                )
            else:
                _, actor_stats = model.actor_loss(
                    obs[ids],
                    kappa[ids],
                    act[ids],
                )

            model.sync_weight()

            if step in RL_LOG_STEPS:
                diag = support_audit(
                    model,
                    audit_obs,
                    audit_act,
                    audit_kappa,
                )

                rec = {
                    "branch": branch_name,
                    "actor_mode": actor_mode,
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

                if actor_mode == "reference":
                    bc_text = "BC=NA"
                else:
                    bc_text = (
                        f"BC={rec['diag/actor_bc_loss']:.4g} "
                        f"gBC/gRL={rec['diag/actor_bc_to_scaled_rl_grad_ratio']}"
                    )

                print(
                    f"{step:4d} "
                    f"|a|={rec['actor_mean_abs']:.4f} "
                    f"sat={rec['actor_frac_abs_gt_0p99']:.3f} "
                    f"Δbeh={rec['policy_behavior_mean_abs_diff']:.4f} "
                    f"OODπ={rec['policy_classifier_ood_fraction']:.3f} "
                    f"Qpi-k={rec['cost_policy_minus_kappa_mean']:+.4g} "
                    f"{bc_text}"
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
            "actor_mode": actor_mode,
            "completed_steps": trajectory[-1]["step"],
            "stop": stop,
            "trajectory": trajectory,
            "last": trajectory[-1],
        }

    report["elapsed_seconds"] = time.time() - started

    control = report["branches"][
        "warmstart_reference_control"
    ]
    treatment = report["branches"][
        "warmstart_normbc_treatment"
    ]

    if control["stop"] is not None and treatment["stop"] is None:
        verdict = "ONGOING_BC_QUALIFIED_STABILITY_PASS"
    elif control["stop"] is not None and treatment["stop"] is not None:
        verdict = "BOTH_UNSTABLE"
    elif control["stop"] is None and treatment["stop"] is not None:
        verdict = "ONGOING_BC_REJECTED_CONTROL_STABLER"
    else:
        verdict = "BOTH_SURVIVED_REQUIRES_METRIC_COMPARISON"

    report["paired_verdict"] = verdict

    REPORT.write_text(
        json.dumps(report, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print("V3-O SUMMARY")
    print("=" * 88)
    print("PAIRED VERDICT:", verdict)

    for branch_name, _ in BRANCHES:
        b = report["branches"][branch_name]
        last = b["last"]
        print(
            branch_name,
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
        )
        print(
            "  Qpi-k=",
            last["cost_policy_minus_kappa_mean"],
        )
        if b["actor_mode"] == "normalized_bc" and last["step"] > 0:
            print(
                "  BC loss=",
                last["diag/actor_bc_loss"],
                "BC/scaled-RL grad=",
                last[
                    "diag/actor_bc_to_scaled_rl_grad_ratio"
                ],
                "RL-BC cosine=",
                last[
                    "diag/actor_scaled_rl_bc_grad_cosine"
                ],
                "RL scale=",
                last["diag/actor_rl_scale"],
            )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-O PILOT COMPLETE")


if __name__ == "__main__":
    main()
