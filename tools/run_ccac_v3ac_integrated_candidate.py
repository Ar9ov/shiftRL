#!/usr/bin/env python3
"""
CCAC-HVAC V3-AC: integrated corrected candidate.

This is an implementation run, not another mechanism micro-audit.

Validated ingredients carried forward
-------------------------------------
- gamma_c = 1
- cost critic lr = 1e-4
- cost OOD coefficient = s = 1/288
- actor safety residual restored to source units (x288)
- actor_lag residual restored to source units (x288)
- ongoing normalized BC

New implementation changes
--------------------------
1) Zero-budget behavior boundary:
   For LOGGED behavior transitions with exact kappa=0, the verified dataset
   has cost=0 and next_kappa=0 exactly. Their Bellman target is therefore
   overridden to 0 instead of bootstrapping a positive target-network offset.

   This applies only to the logged behavior-action Bellman target.
   Generated OOD actions remain governed by the conservative OOD term.

2) Distribution-support BC:
   Instead of BC only on the deterministic actor mean, use
       0.5 * MSE(pi_deterministic, a_behavior)
     + 0.5 * MSE(pi_stochastic,    a_behavior)
   so the Gaussian variance is directly regularized too.

3) qc_lag source-unit residual (adaptive branch only):
   qc_lag sees (Qc_ood-kappa)/s, consistent with original cost units.

Branches
--------
A) integrated_qclag_frozen
B) integrated_qclag_adaptive

Both use adaptive actor_lag with source-unit residual.

500 updates each, paired RNG/batches. This is intended as a bounded
integrated validation candidate before longer training.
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

ROOT = Path(__file__).resolve().parents[1]

V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"
V3O_PATH = Path(__file__).resolve().parent / "run_ccac_v3o_ongoing_bc_actor_pilot.py"
V3V_PATH = Path(__file__).resolve().parent / "run_ccac_v3v_scale_consistent_ood_weight.py"
V3Y_PATH = Path(__file__).resolve().parent / "run_ccac_v3y_actorlag_residual_unit_audit.py"
V3AB_PATH = Path(__file__).resolve().parent / "run_ccac_v3ab_zero_budget_bellman_anchor_audit.py"

OUT = ROOT / "results/ccac_v3ac_integrated_candidate_v1"
REPORT = OUT / "candidate_report.json"
LOG = OUT / "candidate_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"

EXPECTED_V3M_SHA256 = "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
EXPECTED_V3O_SHA256 = "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
EXPECTED_V3V_SHA256 = "97d2806f4157a0d90ae4428becbaacd732696d7b05f6bb3bc80633341b425ad9"
EXPECTED_V3Y_SHA256 = "a13e2d5d5c11c2243ceb296df645b66abe2697c695ce90411f70849c1a7af486"
EXPECTED_V3AB_SHA256 = "a4710b94ec2133f396a5093bacdcbaaaadd58ffbfdaf5bcaae72f2056502a4de"

SEED = 0
BATCH = 512
STEPS = 500
LOG_STEPS = {0,1,5,10,25,50,75,100,150,200,300,400,500}

BC_STEPS = 2000
ALPHA = 1.0
EPS = 1e-8

S = 1.0 / 288.0
SOURCE_SCALE = 1.0 / S
OOD_WEIGHT = S

COST_CRITIC_LR = 1e-4
REWARD_CRITIC_LR = v3m.REWARD_CRITIC_LR
ACTOR_LR = v3m.ACTOR_LR
ACTOR_LAG_LR = v3m.ACTOR_LR
QC_LAG_LR = v3m.ACTOR_LR
DUAL_REG = 0.01

AUDIT_N = 2048

BRANCHES = (
    ("integrated_qclag_frozen", False),
    ("integrated_qclag_adaptive", True),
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


def make_cost_update(adaptive_qclag: bool):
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
            [next_observations, next_cost_thresholds[:, None]], dim=1
        )

        _, qc_list = self.cost_critic.predict(sc, actions)

        with torch.no_grad():
            next_action, _ = self._actor_forward(next_sc, False, True)
            qc_targ, _ = self.cost_critic_old.predict(next_sc, next_action)

            backup = v3m.cost_bellman_backup(
                costs, qc_targ, done, self.gamma_c
            )

            # Verified zero-budget behavior boundary.
            zero_mask = cost_thresholds == 0
            backup = torch.where(
                zero_mask,
                torch.zeros_like(backup),
                backup,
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
            ood_mask = (
                self.classifier.predict(
                    generated_sac,
                    self.ood_threshold,
                )
                == 1
            )

        bellman = self.cost_critic.loss(backup, qc_list).mean()

        ood_unweighted = torch.zeros(
            (), dtype=bellman.dtype, device=bellman.device
        )
        weighted_ood = torch.zeros_like(ood_unweighted)

        qclambda_pre_mean = None
        qclambda_post_mean = None
        ood_q_mean = None
        ood_resid_scaled_mean = None
        ood_resid_source_mean = None
        qc_dual_constraint_value = 0.0
        qc_dual_reg_value = 0.0

        if int(ood_mask.sum().item()) > 0:
            ood_sa = generated_sa[ood_mask]
            ood_cost = cost_thresholds[ood_mask]

            ood_s = ood_sa[:, :self.state_dim]
            ood_a = ood_sa[:, self.state_dim:]
            ood_sc = torch.cat([ood_s, ood_cost[:, None]], dim=1)

            qc_ood, _ = self.cost_critic.predict(ood_sc, ood_a)
            qc_ood_detach = qc_ood.detach()

            log_lambda = self.qc_lag(
                ood_cost[:, None]
            ).squeeze().clamp(-20.0, self.max_lag)
            qclambda_pre = log_lambda.exp()

            ood_resid_scaled = qc_ood - ood_cost

            ood_unweighted = (
                -qclambda_pre.detach() * ood_resid_scaled
            ).mean()
            weighted_ood = OOD_WEIGHT * ood_unweighted

            ood_q_mean = float(qc_ood_detach.mean().item())
            ood_resid_scaled_mean = float(
                (qc_ood_detach - ood_cost).mean().item()
            )
            ood_resid_source_mean = float(
                (
                    SOURCE_SCALE
                    * (qc_ood_detach - ood_cost)
                ).mean().item()
            )
            qclambda_pre_mean = float(
                qclambda_pre.detach().mean().item()
            )

        total = bellman + weighted_ood

        self.cost_critic_optim.zero_grad()
        total.backward()
        self.cost_critic_optim.step()

        if int(ood_mask.sum().item()) > 0 and adaptive_qclag:
            resid_source_detached = (
                SOURCE_SCALE
                * (qc_ood_detach - ood_cost)
            )

            qc_dual_constraint = (
                qclambda_pre * resid_source_detached
            ).mean()

            qc_dual_reg = sum(
                DUAL_REG * torch.norm(p) ** 2
                for p in self.qc_lag.parameters()
            )

            qc_dual_total = (
                qc_dual_constraint + qc_dual_reg
            )

            self.qc_lag_optim.zero_grad()
            qc_dual_total.backward()
            self.qc_lag_optim.step()

            qc_dual_constraint_value = float(
                qc_dual_constraint.detach().item()
            )
            qc_dual_reg_value = float(
                qc_dual_reg.detach().item()
            )

        if int(ood_mask.sum().item()) > 0:
            with torch.no_grad():
                qclambda_post = self.qc_lag(
                    ood_cost[:, None]
                ).squeeze().clamp(
                    -20.0, self.max_lag
                ).exp()

            qclambda_post_mean = float(
                qclambda_post.mean().item()
            )

        return total, {
            "loss/cost_critic_loss": float(total.detach().item()),
            "loss/bellman_only": float(bellman.detach().item()),
            "loss/ood_unweighted": float(
                ood_unweighted.detach().item()
            ),
            "loss/ood_weighted": float(
                weighted_ood.detach().item()
            ),
            "loss/qc": float(qc_targ.mean().item()),
            "diag/zero_fraction_batch": float(
                zero_mask.float().mean().item()
            ),
            "diag/qclambda_pre_mean": qclambda_pre_mean,
            "diag/qclambda_post_mean": qclambda_post_mean,
            "diag/ood_q_mean": ood_q_mean,
            "diag/ood_resid_scaled_mean": ood_resid_scaled_mean,
            "diag/ood_resid_source_mean": ood_resid_source_mean,
            "diag/qc_dual_constraint": qc_dual_constraint_value,
            "diag/qc_dual_reg": qc_dual_reg_value,
        }

    return update


def make_actor_update():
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

        # Stochastic action is the canonical CCAC training action.
        action_stoch, _ = self._actor_forward(
            sc, False, True
        )

        qr_pi, _ = self.critic.predict(
            sc, action_stoch
        )
        qc_pi, _ = self.cost_critic.predict(
            sc, action_stoch
        )
        qc_pi_detach = qc_pi.detach()

        log_lambda = self.actor_lag(
            cost_thresholds[:, None]
        ).squeeze().clamp(
            -20.0, self.max_lag
        )
        lambda_pre = log_lambda.exp()

        residual_scaled = (
            qc_pi - cost_thresholds
        )
        residual_source = (
            SOURCE_SCALE * residual_scaled
        )

        reward_per = -qr_pi
        safety_per = (
            lambda_pre.detach()
            * residual_source
        )
        ccac_per = reward_per + safety_per

        rl_scale = (
            ALPHA
            / (
                ccac_per.detach()
                .abs()
                .mean()
                + EPS
            )
        )

        rl_obj = rl_scale * ccac_per.mean()

        action_det, _ = self._actor_forward(
            sc, True, False
        )

        bc_det = F.mse_loss(
            action_det,
            behavior_actions,
        )
        bc_stoch = F.mse_loss(
            action_stoch,
            behavior_actions,
        )

        # Keep total BC scale comparable while constraining variance.
        bc_loss = 0.5 * (
            bc_det + bc_stoch
        )

        total_actor = rl_obj + bc_loss

        params = tuple(self.actor.parameters())

        reward_grads = torch.autograd.grad(
            reward_per.mean(),
            params,
            retain_graph=True,
            allow_unused=True,
        )
        safety_grads = torch.autograd.grad(
            safety_per.mean(),
            params,
            retain_graph=True,
            allow_unused=True,
        )

        reward_grad = grad_l2(reward_grads)
        safety_grad = grad_l2(safety_grads)

        self.actor_optim.zero_grad()
        total_actor.backward()
        self.actor_optim.step()

        # Actor-side dual in source cost units.
        resid_source_detached = (
            SOURCE_SCALE
            * (
                qc_pi_detach
                - cost_thresholds
            )
        )

        dual_constraint = (
            -lambda_pre
            * resid_source_detached
        ).mean()

        dual_reg = sum(
            DUAL_REG * torch.norm(p) ** 2
            for p in self.actor_lag.parameters()
        )

        dual_total = dual_constraint + dual_reg

        self.actor_lag_optim.zero_grad()
        dual_total.backward()
        self.actor_lag_optim.step()

        with torch.no_grad():
            lambda_post = self.actor_lag(
                cost_thresholds[:, None]
            ).squeeze().clamp(
                -20.0, self.max_lag
            ).exp()

            _, _, dist = self.actor(
                sc,
                deterministic=False,
                with_logprob=False,
                with_distribution=True,
            )
            log_std_mean = float(
                torch.log(
                    dist.scale.clamp_min(1e-30)
                ).mean().item()
            )
            std_mean = float(
                dist.scale.mean().item()
            )

        for p in self.critic.parameters():
            p.requires_grad_(True)
        for p in self.cost_critic.parameters():
            p.requires_grad_(True)

        return total_actor, {
            "loss/actor_loss": float(
                total_actor.detach().item()
            ),
            "loss/actor_rl_obj": float(
                rl_obj.detach().item()
            ),
            "loss/actor_bc_det": float(
                bc_det.detach().item()
            ),
            "loss/actor_bc_stoch": float(
                bc_stoch.detach().item()
            ),
            "loss/actor_bc_mixed": float(
                bc_loss.detach().item()
            ),
            "loss/loss_actor_lag": float(
                dual_total.detach().item()
            ),
            "diag/actor_rl_scale": float(
                rl_scale.detach().item()
            ),
            "diag/actor_lambda_pre_mean": float(
                lambda_pre.detach().mean().item()
            ),
            "diag/actor_lambda_post_mean": float(
                lambda_post.mean().item()
            ),
            "diag/actor_dual_constraint": float(
                dual_constraint.detach().item()
            ),
            "diag/actor_dual_reg": float(
                dual_reg.detach().item()
            ),
            "diag/actor_reward_grad_l2": reward_grad,
            "diag/actor_safety_grad_l2": safety_grad,
            "diag/actor_safety_to_reward_grad_ratio": (
                safety_grad / reward_grad
                if reward_grad > 0
                else None
            ),
            "diag/actor_log_std_mean": log_std_mean,
            "diag/actor_std_mean": std_mean,
            "diag/qc_pi_mean": float(
                qc_pi_detach.mean().item()
            ),
            "diag/kappa_batch_mean": float(
                cost_thresholds.mean().item()
            ),
            "diag/resid_scaled_mean": float(
                (
                    qc_pi_detach
                    - cost_thresholds
                ).mean().item()
            ),
            "diag/resid_source_mean": float(
                resid_source_detached.mean().item()
            ),
        }

    return actor_loss


@torch.no_grad()
def audit_model(
    model,
    zero_obs,
    zero_act,
    zero_kappa,
    pos_obs,
    pos_act,
    pos_kappa,
):
    def cohort(obs, beh, kappa):
        sc = torch.cat(
            [obs, kappa[:, None]],
            dim=1,
        )

        det, _ = self_actor_forward(
            model, sc, True
        )
        stoch, _ = self_actor_forward(
            model, sc, False
        )

        qbeh, _ = model.cost_critic.predict(
            sc, beh
        )
        qdet, _ = model.cost_critic.predict(
            sc, det
        )
        qstoch, _ = model.cost_critic.predict(
            sc, stoch
        )

        det_sac = torch.cat(
            [obs, det, kappa[:, None]],
            dim=1,
        )
        stoch_sac = torch.cat(
            [obs, stoch, kappa[:, None]],
            dim=1,
        )

        ood_det = (
            model.classifier.predict(
                det_sac,
                model.ood_threshold,
            )
            == 1
        ).float().mean()

        ood_stoch = (
            model.classifier.predict(
                stoch_sac,
                model.ood_threshold,
            )
            == 1
        ).float().mean()

        return {
            "qbeh": float(qbeh.mean().item()),
            "qdet": float(qdet.mean().item()),
            "qstoch": float(qstoch.mean().item()),
            "resid_det": float(
                (qdet - kappa).mean().item()
            ),
            "resid_stoch": float(
                (qstoch - kappa).mean().item()
            ),
            "dbeh_det": float(
                (det - beh).abs().mean().item()
            ),
            "dbeh_stoch": float(
                (stoch - beh).abs().mean().item()
            ),
            "ood_det": float(ood_det.item()),
            "ood_stoch": float(ood_stoch.item()),
            "action_abs_det": float(
                det.abs().mean().item()
            ),
            "action_abs_stoch": float(
                stoch.abs().mean().item()
            ),
        }

    return {
        "zero": cohort(
            zero_obs, zero_act, zero_kappa
        ),
        "positive": cohort(
            pos_obs, pos_act, pos_kappa
        ),
    }


def self_actor_forward(model, sc, deterministic):
    return model._actor_forward(
        sc,
        deterministic,
        False,
    )


def main():
    print("=" * 92)
    print("CCAC-HVAC V3-AC INTEGRATED CORRECTED CANDIDATE")
    print("=" * 92)

    for path, expected, label in (
        (V3M_PATH, EXPECTED_V3M_SHA256, "V3-M"),
        (V3O_PATH, EXPECTED_V3O_SHA256, "V3-O"),
        (V3V_PATH, EXPECTED_V3V_SHA256, "V3-V"),
        (V3Y_PATH, EXPECTED_V3Y_SHA256, "V3-Y"),
        (V3AB_PATH, EXPECTED_V3AB_SHA256, "V3-AB"),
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
        ds.observations, dtype=torch.float32
    )
    next_obs = torch.as_tensor(
        ds.next_observations, dtype=torch.float32
    )
    act = torch.as_tensor(
        ds.actions, dtype=torch.float32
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
        ds.done, dtype=torch.float32
    )

    zero_all = torch.where(
        kappa == 0
    )[0].cpu().numpy()
    pos_all = torch.where(
        kappa > 0
    )[0].cpu().numpy()

    cohort_rng = np.random.RandomState(20261103)

    zero_idx = torch.as_tensor(
        cohort_rng.choice(
            zero_all,
            size=min(AUDIT_N, len(zero_all)),
            replace=False,
        ),
        dtype=torch.long,
    )
    pos_idx = torch.as_tensor(
        cohort_rng.choice(
            pos_all,
            size=min(AUDIT_N, len(pos_all)),
            replace=False,
        ),
        dtype=torch.long,
    )

    zero_obs = obs[zero_idx]
    zero_act = act[zero_idx]
    zero_kappa = kappa[zero_idx]

    pos_obs = obs[pos_idx]
    pos_act = act[pos_idx]
    pos_kappa = kappa[pos_idx]

    # Shared BC warm start.
    warm = v3m.build_model(ds)
    v3m.load_frozen_generator(warm)
    warm.setup_optimizers(
        actor_lr=ACTOR_LR,
        critic_lr=REWARD_CRITIC_LR,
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
    v3o.BC_LOG_STEPS = {
        0,1,100,500,1000,2000
    }

    if BC_LOG.exists():
        BC_LOG.unlink()

    bc_records = v3o.bc_warmstart(
        warm,
        obs,
        act,
        kappa,
        zero_obs,
        zero_act,
        zero_kappa,
    )

    v3o.BC_LOG = old_bc_log
    v3o.BC_STEPS = old_bc_steps
    v3o.BC_LOG_STEPS = old_bc_log_steps

    warm_state = copy.deepcopy(
        warm.state_dict()
    )

    report = {
        "version": "ccac_v3ac_integrated_candidate_v1",
        "scientific_role": "integrated implementation candidate",
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "v3m_sha256": sha256(V3M_PATH),
        "v3o_sha256": sha256(V3O_PATH),
        "v3v_sha256": sha256(V3V_PATH),
        "v3y_sha256": sha256(V3Y_PATH),
        "v3ab_sha256": sha256(V3AB_PATH),
        "seed": SEED,
        "steps": STEPS,
        "cost_scale_s": S,
        "source_residual_scale": SOURCE_SCALE,
        "ood_weight": OOD_WEIGHT,
        "zero_budget_behavior_boundary": True,
        "distribution_bc": "0.5*deterministic_MSE + 0.5*stochastic_MSE",
        "branches": {},
        "shared_bc_warmstart_records": bc_records,
    }

    if LOG.exists():
        LOG.unlink()

    started = time.time()

    for branch_name, adaptive_qclag in BRANCHES:
        print("\n" + "-" * 92)
        print(
            f"BRANCH: {branch_name} adaptive_qclag={adaptive_qclag}"
        )
        print("-" * 92)

        model = v3m.build_model(ds)
        v3m.load_frozen_generator(model)
        model.setup_optimizers(
            actor_lr=ACTOR_LR,
            critic_lr=REWARD_CRITIC_LR,
            vae_lr=v3m.VAE_LR,
        )
        model.load_state_dict(
            warm_state, strict=True
        )

        model.actor_optim = torch.optim.Adam(
            model.actor.parameters(),
            lr=ACTOR_LR,
        )
        model.critic_optim = torch.optim.Adam(
            model.critic.parameters(),
            lr=REWARD_CRITIC_LR,
        )
        model.cost_critic_optim = torch.optim.Adam(
            model.cost_critic.parameters(),
            lr=COST_CRITIC_LR,
        )
        model.actor_lag_optim = torch.optim.Adam(
            model.actor_lag.parameters(),
            lr=ACTOR_LAG_LR,
        )

        for p in model.actor_lag.parameters():
            p.requires_grad_(True)

        if adaptive_qclag:
            for p in model.qc_lag.parameters():
                p.requires_grad_(True)
            model.qc_lag_optim = torch.optim.Adam(
                model.qc_lag.parameters(),
                lr=QC_LAG_LR,
            )
        else:
            for p in model.qc_lag.parameters():
                p.requires_grad_(False)
            model.qc_lag_optim = None

        model.cost_critic_loss_cvae = MethodType(
            make_cost_update(adaptive_qclag),
            model,
        )
        model.actor_loss = MethodType(
            make_actor_update(),
            model,
        )

        v3m.set_rng_state(base_rng)

        model.train()
        v3m.refreeze_generator(model)

        if not adaptive_qclag:
            model.qc_lag.eval()

        batch_rng = np.random.RandomState(
            SEED + 101
        )

        trajectory = []
        stop = None

        def record(step, reward_stats=None, cost_stats=None, actor_stats=None):
            train_rng = v3m.get_rng_state()
            torch.manual_seed(
                900000 + step
            )
            audit = audit_model(
                model,
                zero_obs,
                zero_act,
                zero_kappa,
                pos_obs,
                pos_act,
                pos_kappa,
            )
            v3m.set_rng_state(train_rng)

            rec = {
                "step": step,
                "audit": audit,
            }

            if reward_stats is not None:
                rec["reward_q_target_mean"] = float(
                    reward_stats["loss/qr"]
                )
                rec["reward_critic_loss"] = float(
                    reward_stats["loss/critic_loss"]
                )

            if cost_stats is not None:
                rec.update(cost_stats)

            if actor_stats is not None:
                rec.update(actor_stats)

            trajectory.append(rec)

            with LOG.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "branch": branch_name,
                            **rec,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )

            z = audit["zero"]
            p = audit["positive"]

            if step == 0:
                print(
                    f"{step:4d} "
                    f"ZERO Qbeh={z['qbeh']:.4g} "
                    f"Qdet={z['qdet']:.4g} "
                    f"dDet={z['dbeh_det']:.4f} "
                    f"dStoch={z['dbeh_stoch']:.4f} "
                    f"OODdet={z['ood_det']:.3f} "
                    f"OODstoch={z['ood_stoch']:.3f}"
                )
            else:
                print(
                    f"{step:4d} "
                    f"ZERO Qbeh={z['qbeh']:.4g} "
                    f"Qdet={z['qdet']:.4g} "
                    f"POSres={p['resid_det']:+.4g} "
                    f"lamA={rec['diag/actor_lambda_post_mean']:.4g} "
                    f"lamC={rec['diag/qclambda_post_mean']} "
                    f"logstd={rec['diag/actor_log_std_mean']:.3f} "
                    f"dDet={z['dbeh_det']:.4f} "
                    f"dStoch={z['dbeh_stoch']:.4f} "
                    f"OODdet={z['ood_det']:.3f} "
                    f"OODstoch={z['ood_stoch']:.3f}"
                )

            return rec

        record(0)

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
                rec = record(
                    step,
                    reward_stats,
                    cost_stats,
                    actor_stats,
                )

                z = rec["audit"]["zero"]

                required = [
                    rec["reward_q_target_mean"],
                    rec["reward_critic_loss"],
                    rec["loss/cost_critic_loss"],
                    rec["diag/actor_lambda_post_mean"],
                    z["qbeh"],
                    z["qdet"],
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
                    z["qbeh"] > 5.0
                    or rec["audit"]["positive"]["qbeh"] > 5.0
                ):
                    stop = {
                        "step": step,
                        "reason": "cost inflation guard",
                    }
                elif (
                    z["action_abs_det"] > 0.95
                    or rec["audit"]["positive"]["action_abs_det"] > 0.95
                ):
                    stop = {
                        "step": step,
                        "reason": "deterministic actor saturation guard",
                    }

                if stop is not None:
                    print("STOP:", stop)
                    break

        report["branches"][branch_name] = {
            "adaptive_qclag": adaptive_qclag,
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

    print("\n" + "=" * 92)
    print("V3-AC SUMMARY")
    print("=" * 92)

    for branch_name, adaptive_qclag in BRANCHES:
        b = report["branches"][branch_name]
        x = b["last"]
        z = x["audit"]["zero"]
        p = x["audit"]["positive"]

        print(
            branch_name,
            "adaptive_qclag=",
            adaptive_qclag,
            "completed=",
            b["completed_steps"],
            "stop=",
            b["stop"],
        )

        print(
            "  ZERO Qbeh=",
            z["qbeh"],
            "Qdet=",
            z["qdet"],
            "Qstoch=",
            z["qstoch"],
            "dDet=",
            z["dbeh_det"],
            "dStoch=",
            z["dbeh_stoch"],
            "OODdet=",
            z["ood_det"],
            "OODstoch=",
            z["ood_stoch"],
        )

        print(
            "  POS Qbeh=",
            p["qbeh"],
            "resDet=",
            p["resid_det"],
        )

        if x["step"] > 0:
            print(
                "  actor_lambda=",
                x["diag/actor_lambda_post_mean"],
                "qc_lambda=",
                x["diag/qclambda_post_mean"],
                "log_std=",
                x["diag/actor_log_std_mean"],
                "std=",
                x["diag/actor_std_mean"],
                "bc_det=",
                x["loss/actor_bc_det"],
                "bc_stoch=",
                x["loss/actor_bc_stoch"],
            )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-AC INTEGRATED CANDIDATE COMPLETE")


if __name__ == "__main__":
    main()
