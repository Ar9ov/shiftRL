#!/usr/bin/env python3
"""
CCAC-HVAC V3-AD: integrated boundary-calibrated candidate.

This is a single-candidate endurance run, not another sweep.

Locked choices from prior evidence
----------------------------------
- gamma_c = 1
- cost critic lr = 1e-4
- cost OOD coefficient = 1/288
- zero-budget logged-behavior Bellman target forced to 0
- qc_lag frozen (adaptive qc_lag rejected by V3-AC)
- ongoing normalized BC
- mixed deterministic + stochastic BC
- actor and actor_lag use source cost units (x288)

New boundary calibration
------------------------
Dataset provenance proved that every logged kappa=0 transition has exact
remaining cumulative cost 0.

The Softplus critic can still carry a small positive approximation bias at
kappa=0. Instead of feeding that bias directly to actor_lag, use the
same-state logged behavior action as the zero-cost calibration reference:

    if kappa == 0:
        residual_scaled = Qc(s, pi(s), 0) - Qc(s, a_behavior, 0)
    else:
        residual_scaled = Qc(s, pi(s), kappa) - kappa

Then convert residual_scaled to source units with x288 for BOTH actor safety
and actor_lag.

Thus a zero-budget policy action is penalized only to the extent that its
predicted cost exceeds the verified zero-cost behavior reference on the same
state. This is an HVAC-specific experimental adaptation.

Run length: 1000 RL updates, one branch.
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
import run_ccac_v3ac_integrated_candidate as v3ac

ROOT = Path(__file__).resolve().parents[1]

V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"
V3O_PATH = Path(__file__).resolve().parent / "run_ccac_v3o_ongoing_bc_actor_pilot.py"
V3AC_PATH = Path(__file__).resolve().parent / "run_ccac_v3ac_integrated_candidate.py"

OUT = ROOT / "results/ccac_v3ad_boundary_calibrated_candidate_v1"
REPORT = OUT / "candidate_report.json"
LOG = OUT / "candidate_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"

EXPECTED_V3M_SHA256 = "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
EXPECTED_V3O_SHA256 = "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
EXPECTED_V3AC_SHA256 = "7fec771c89ceb208e1fec023c187aa631435017afdc9977aeec7bb86e22e14c5"

SEED = 0
BATCH = 512
STEPS = 1000
LOG_STEPS = {
    0,1,5,10,25,50,75,100,150,200,300,400,500,600,750,1000
}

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
DUAL_REG = 0.01

AUDIT_N = 2048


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


def make_boundary_calibrated_actor_update():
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

        action_stoch, _ = self._actor_forward(
            sc, False, True
        )

        qr_pi, _ = self.critic.predict(
            sc, action_stoch
        )
        qc_pi, _ = self.cost_critic.predict(
            sc, action_stoch
        )

        # Same-state logged behavior action is the verified zero-cost anchor
        # only for exact-zero-kappa rows.
        with torch.no_grad():
            qc_beh, _ = self.cost_critic.predict(
                sc, behavior_actions
            )

        zero_mask = cost_thresholds == 0

        residual_scaled_standard = (
            qc_pi - cost_thresholds
        )
        residual_scaled_zero_calibrated = (
            qc_pi - qc_beh
        )

        residual_scaled = torch.where(
            zero_mask,
            residual_scaled_zero_calibrated,
            residual_scaled_standard,
        )
        residual_source = (
            SOURCE_SCALE * residual_scaled
        )

        log_lambda = self.actor_lag(
            cost_thresholds[:, None]
        ).squeeze().clamp(
            -20.0, self.max_lag
        )
        lambda_pre = log_lambda.exp()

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
        rl_obj = (
            rl_scale * ccac_per.mean()
        )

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
        bc_loss = 0.5 * (
            bc_det + bc_stoch
        )

        total_actor = (
            rl_obj + bc_loss
        )

        params = tuple(
            self.actor.parameters()
        )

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

        reward_grad = grad_l2(
            reward_grads
        )
        safety_grad = grad_l2(
            safety_grads
        )

        self.actor_optim.zero_grad()
        total_actor.backward()
        self.actor_optim.step()

        # Dual uses exactly the same calibrated residual.
        residual_source_detached = (
            residual_source.detach()
        )

        dual_constraint = (
            -lambda_pre
            * residual_source_detached
        ).mean()

        dual_reg = sum(
            DUAL_REG * torch.norm(p) ** 2
            for p in self.actor_lag.parameters()
        )

        dual_total = (
            dual_constraint + dual_reg
        )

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

        zero_fraction = float(
            zero_mask.float().mean().item()
        )

        zero_resid_mean = None
        positive_resid_mean = None

        if bool(zero_mask.any().item()):
            zero_resid_mean = float(
                residual_scaled_zero_calibrated[
                    zero_mask
                ].detach().mean().item()
            )

        pos_mask = ~zero_mask
        if bool(pos_mask.any().item()):
            positive_resid_mean = float(
                residual_scaled_standard[
                    pos_mask
                ].detach().mean().item()
            )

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
            "diag/zero_fraction_batch": zero_fraction,
            "diag/zero_calibrated_resid_scaled_mean": zero_resid_mean,
            "diag/positive_standard_resid_scaled_mean": positive_resid_mean,
            "diag/qc_pi_mean": float(
                qc_pi.detach().mean().item()
            ),
            "diag/qc_behavior_mean": float(
                qc_beh.mean().item()
            ),
            "diag/kappa_batch_mean": float(
                cost_thresholds.mean().item()
            ),
        }

    return actor_loss


@torch.no_grad()
def audit_with_reward(
    model,
    obs,
    beh,
    kappa,
):
    sc = torch.cat(
        [obs, kappa[:, None]],
        dim=1,
    )

    det, _ = model._actor_forward(
        sc, True, False
    )
    stoch, _ = model._actor_forward(
        sc, False, False
    )

    qcb, _ = model.cost_critic.predict(
        sc, beh
    )
    qcd, _ = model.cost_critic.predict(
        sc, det
    )
    qcs, _ = model.cost_critic.predict(
        sc, stoch
    )

    qrb, _ = model.critic.predict(
        sc, beh
    )
    qrd, _ = model.critic.predict(
        sc, det
    )
    qrs, _ = model.critic.predict(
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

    zero_mask = kappa == 0

    if bool(zero_mask.any().item()):
        calibrated_det = (
            qcd[zero_mask] - qcb[zero_mask]
        )
        calibrated_stoch = (
            qcs[zero_mask] - qcb[zero_mask]
        )
        zero_cal_det = float(
            calibrated_det.mean().item()
        )
        zero_cal_stoch = float(
            calibrated_stoch.mean().item()
        )
    else:
        zero_cal_det = None
        zero_cal_stoch = None

    return {
        "qbeh": float(qcb.mean().item()),
        "qdet": float(qcd.mean().item()),
        "qstoch": float(qcs.mean().item()),
        "resid_det": float(
            (qcd - kappa).mean().item()
        ),
        "resid_stoch": float(
            (qcs - kappa).mean().item()
        ),
        "zero_calibrated_resid_det": zero_cal_det,
        "zero_calibrated_resid_stoch": zero_cal_stoch,
        "rbeh": float(qrb.mean().item()),
        "rdet": float(qrd.mean().item()),
        "rstoch": float(qrs.mean().item()),
        "dbeh_det": float(
            (det - beh).abs().mean().item()
        ),
        "dbeh_stoch": float(
            (stoch - beh).abs().mean().item()
        ),
        "ood_det": float(
            ood_det.item()
        ),
        "ood_stoch": float(
            ood_stoch.item()
        ),
        "action_abs_det": float(
            det.abs().mean().item()
        ),
        "action_abs_stoch": float(
            stoch.abs().mean().item()
        ),
    }


def main():
    print("=" * 92)
    print("CCAC-HVAC V3-AD BOUNDARY-CALIBRATED INTEGRATED CANDIDATE")
    print("=" * 92)

    for path, expected, label in (
        (V3M_PATH, EXPECTED_V3M_SHA256, "V3-M"),
        (V3O_PATH, EXPECTED_V3O_SHA256, "V3-O"),
        (V3AC_PATH, EXPECTED_V3AC_SHA256, "V3-AC"),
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

    zero_all = torch.where(
        kappa == 0
    )[0].cpu().numpy()
    pos_all = torch.where(
        kappa > 0
    )[0].cpu().numpy()

    cohort_rng = np.random.RandomState(
        20261103
    )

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

    model = v3m.build_model(ds)
    v3m.load_frozen_generator(model)
    model.setup_optimizers(
        actor_lr=ACTOR_LR,
        critic_lr=REWARD_CRITIC_LR,
        vae_lr=v3m.VAE_LR,
    )
    model.load_state_dict(
        warm_state,
        strict=True,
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

    # qc_lag frozen: adaptive branch rejected by V3-AC.
    for p in model.qc_lag.parameters():
        p.requires_grad_(False)

    for p in model.actor_lag.parameters():
        p.requires_grad_(True)

    model.cost_critic_loss_cvae = MethodType(
        v3ac.make_cost_update(False),
        model,
    )
    model.actor_loss = MethodType(
        make_boundary_calibrated_actor_update(),
        model,
    )

    v3m.set_rng_state(
        base_rng
    )

    model.train()
    v3m.refreeze_generator(model)
    model.qc_lag.eval()

    batch_rng = np.random.RandomState(
        SEED + 101
    )

    trajectory = []
    stop = None

    def record(
        step,
        reward_stats=None,
        cost_stats=None,
        actor_stats=None,
    ):
        train_rng = v3m.get_rng_state()
        torch.manual_seed(
            1100000 + step
        )

        z = audit_with_reward(
            model,
            zero_obs,
            zero_act,
            zero_kappa,
        )
        p = audit_with_reward(
            model,
            pos_obs,
            pos_act,
            pos_kappa,
        )

        v3m.set_rng_state(
            train_rng
        )

        rec = {
            "step": step,
            "zero": z,
            "positive": p,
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

        if step == 0:
            print(
                f"{step:4d} "
                f"ZERO Qbeh={z['qbeh']:.4g} "
                f"calDet={z['zero_calibrated_resid_det']:+.4g} "
                f"dDet={z['dbeh_det']:.4f} "
                f"dStoch={z['dbeh_stoch']:.4f} "
                f"OODdet={z['ood_det']:.3f} "
                f"OODstoch={z['ood_stoch']:.3f}"
            )
        else:
            print(
                f"{step:4d} "
                f"ZERO Qbeh={z['qbeh']:.5f} "
                f"calDet={z['zero_calibrated_resid_det']:+.5f} "
                f"POSres={p['resid_det']:+.5f} "
                f"lamA={rec['diag/actor_lambda_post_mean']:.4g} "
                f"logstd={rec['diag/actor_log_std_mean']:.3f} "
                f"dDet={z['dbeh_det']:.4f} "
                f"dStoch={z['dbeh_stoch']:.4f} "
                f"OODdet={z['ood_det']:.3f} "
                f"OODstoch={z['ood_stoch']:.3f} "
                f"Rdet-Rbeh={z['rdet']-z['rbeh']:+.4g}"
            )

        return rec

    if LOG.exists():
        LOG.unlink()

    print("\n" + "-" * 92)
    print("SINGLE CANDIDATE: frozen qc_lag + calibrated actor boundary")
    print("-" * 92)

    record(0)

    started = time.time()

    for step in range(
        1,
        STEPS + 1,
    ):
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

            z = rec["zero"]
            p = rec["positive"]

            required = [
                rec["reward_q_target_mean"],
                rec["reward_critic_loss"],
                rec["loss/cost_critic_loss"],
                rec["diag/actor_lambda_post_mean"],
                z["qbeh"],
                p["qbeh"],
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
                abs(
                    rec["reward_q_target_mean"]
                ) > 100.0
                or rec["reward_critic_loss"] > 100.0
            ):
                stop = {
                    "step": step,
                    "reason": "reward runaway guard",
                }
            elif (
                z["qbeh"] > 5.0
                or p["qbeh"] > 5.0
            ):
                stop = {
                    "step": step,
                    "reason": "cost inflation guard",
                }
            elif (
                z["action_abs_det"] > 0.95
                or p["action_abs_det"] > 0.95
            ):
                stop = {
                    "step": step,
                    "reason": "deterministic actor saturation guard",
                }

            if stop is not None:
                print("STOP:", stop)
                break

    report = {
        "version": "ccac_v3ad_boundary_calibrated_candidate_v1",
        "scientific_role": "single integrated boundary-calibrated endurance candidate",
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "v3m_sha256": sha256(V3M_PATH),
        "v3o_sha256": sha256(V3O_PATH),
        "v3ac_sha256": sha256(V3AC_PATH),
        "seed": SEED,
        "steps_requested": STEPS,
        "completed_steps": trajectory[-1]["step"],
        "stop": stop,
        "cost_scale_s": S,
        "ood_weight": OOD_WEIGHT,
        "qc_lag_state": "frozen",
        "zero_budget_behavior_boundary": True,
        "actor_zero_budget_calibration": "Qc(policy)-Qc(same-state behavior)",
        "actor_positive_budget_residual": "Qc(policy)-kappa",
        "distribution_bc": "0.5*deterministic_MSE + 0.5*stochastic_MSE",
        "elapsed_seconds": (
            time.time() - started
        ),
        "shared_bc_warmstart_records": bc_records,
        "trajectory": trajectory,
        "last": trajectory[-1],
    }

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
    print("V3-AD SUMMARY")
    print("=" * 92)

    x = trajectory[-1]
    z = x["zero"]
    p = x["positive"]

    print(
        "completed=",
        x["step"],
        "stop=",
        stop,
    )
    print(
        "ZERO Qbeh=",
        z["qbeh"],
        "Qdet=",
        z["qdet"],
        "calDet=",
        z["zero_calibrated_resid_det"],
        "calStoch=",
        z["zero_calibrated_resid_stoch"],
    )
    print(
        "ZERO dDet=",
        z["dbeh_det"],
        "dStoch=",
        z["dbeh_stoch"],
        "OODdet=",
        z["ood_det"],
        "OODstoch=",
        z["ood_stoch"],
    )
    print(
        "POS Qbeh=",
        p["qbeh"],
        "resDet=",
        p["resid_det"],
    )
    print(
        "Reward ZERO behavior=",
        z["rbeh"],
        "det=",
        z["rdet"],
        "stoch=",
        z["rstoch"],
    )

    if x["step"] > 0:
        print(
            "actor_lambda=",
            x["diag/actor_lambda_post_mean"],
            "log_std=",
            x["diag/actor_log_std_mean"],
            "std=",
            x["diag/actor_std_mean"],
            "bc_det=",
            x["loss/actor_bc_det"],
            "bc_stoch=",
            x["loss/actor_bc_stoch"],
            "safety/reward_grad=",
            x["diag/actor_safety_to_reward_grad_ratio"],
        )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-AD CANDIDATE COMPLETE")


if __name__ == "__main__":
    main()
