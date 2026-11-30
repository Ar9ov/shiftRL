#!/usr/bin/env python3
# STAGE14C DERIVED TREATMENT: original V3-AE SHA256 a039654ae36b034e93e335ac6a5ca11a89987a802b7aabe4ed151ef832ed7419
# DO NOT overwrite frozen V3-AE. All previous experimental artifacts are read-only.
"""
CCAC-HVAC V3-AE: anchored integrated candidate.

Goal
----
Keep the optimization stability achieved by V3-AD while fixing the remaining
cost-critic under-calibration on positive-budget transitions.

Dataset provenance already established that kappa is the exact undiscounted
remaining behavior-trajectory cost-to-go (gamma_c=1), with exact zero suffixes.

Cost-critic objective
---------------------
For logged behavior actions, each head receives two same-unit squared targets:

    0.5 * Bellman_MSE
  + 0.5 * MonteCarloAnchor_MSE(Qc(s,a_behavior,kappa), kappa)
  + (1/288) * conservative_OOD_term

The Monte-Carlo anchor is auxiliary: Bellman learning remains present.
This avoids waiting for a 288-step horizon to propagate through a slowly
moving target network before the actor dual sees calibrated positive costs.

Other locked choices
--------------------
- gamma_c = 1
- cost critic lr = 1e-4
- OOD coefficient = 1/288
- zero-budget behavior Bellman target = 0
- qc_lag frozen
- actor zero-budget residual = Qc(policy)-Qc(same-state behavior)
- positive-budget residual = Qc(policy)-kappa
- actor/actor_lag residuals converted to source units x288
- mixed deterministic + stochastic BC
- actor_lag adaptive

Phases
------
1) Existing deterministic BC warm-start: 2000 steps.
2) Distribution-BC refinement: 500 steps.
3) Anchored cost-critic pretraining with actor frozen: 1500 steps.
4) Joint anchored training: 2000 steps.

A final checkpoint is saved for subsequent evaluation.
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

from shiftsafe_stage14c_input_hooks import InputStats, attach_input_hooks
import run_ccac_v3m_cost_lr_actor_pilot as v3m
import run_ccac_v3o_ongoing_bc_actor_pilot as v3o
import run_ccac_v3ad_boundary_calibrated_candidate as v3ad

ROOT = Path(__file__).resolve().parents[1]

V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"
V3O_PATH = Path(__file__).resolve().parent / "run_ccac_v3o_ongoing_bc_actor_pilot.py"
V3AD_PATH = Path(__file__).resolve().parent / "run_ccac_v3ad_boundary_calibrated_candidate.py"

OUT = ROOT / "results/ccac_stage14c_obs_kappa_v1"
REPORT = OUT / "candidate_report.json"
LOG = OUT / "candidate_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"
CHECKPOINT = OUT / "candidate_model.pt"

EXPECTED_V3M_SHA256 = "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
EXPECTED_V3O_SHA256 = "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
EXPECTED_V3AD_SHA256 = "a739b494800f2e9906a2942611ec86efd6ee938e3991778a51db94e8ce4ecd82"

SEED = 0
BATCH = 512

BC_STEPS = 2000
DIST_BC_STEPS = 500
COST_PRETRAIN_STEPS = 1500
JOINT_STEPS = 2000

DIST_BC_LOG_STEPS = {0,1,5,10,25,50,100,250,500}
COST_PRETRAIN_LOG_STEPS = {0,1,5,10,25,50,100,250,500,750,1000,1500}
JOINT_LOG_STEPS = {
    0,1,5,10,25,50,100,200,300,500,750,1000,1250,1500,1750,2000
}

S = 1.0 / 288.0
SOURCE_SCALE = 1.0 / S
OOD_WEIGHT = S

BELLMAN_WEIGHT = 0.5
MC_ANCHOR_WEIGHT = 0.5

COST_CRITIC_LR = 1e-4
REWARD_CRITIC_LR = v3m.REWARD_CRITIC_LR
ACTOR_LR = v3m.ACTOR_LR
ACTOR_LAG_LR = v3m.ACTOR_LR

AUDIT_ZERO_N = 2048
AUDIT_POS_N = 4096


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def corrcoef_np(x, y):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    sx = x.std()
    sy = y.std()
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def make_anchored_cost_update():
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
        sc = torch.cat(
            [observations, cost_thresholds[:, None]],
            dim=1,
        )
        next_sc = torch.cat(
            [next_observations, next_cost_thresholds[:, None]],
            dim=1,
        )

        _, qc_list = self.cost_critic.predict(
            sc, actions
        )

        with torch.no_grad():
            next_action, _ = self._actor_forward(
                next_sc, False, True
            )
            qc_targ, _ = self.cost_critic_old.predict(
                next_sc, next_action
            )

            bellman_backup = v3m.cost_bellman_backup(
                costs,
                qc_targ,
                done,
                self.gamma_c,
            )

            zero_mask = cost_thresholds == 0
            bellman_backup = torch.where(
                zero_mask,
                torch.zeros_like(bellman_backup),
                bellman_backup,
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

        bellman_loss = self.cost_critic.loss(
            bellman_backup,
            qc_list,
        ).mean()

        # Exact behavior-trajectory Monte Carlo anchor already stored in kappa.
        mc_anchor_loss = self.cost_critic.loss(
            cost_thresholds,
            qc_list,
        ).mean()

        ood_unweighted = torch.zeros(
            (), dtype=bellman_loss.dtype, device=bellman_loss.device
        )
        ood_weighted = torch.zeros_like(
            ood_unweighted
        )

        qclambda_mean = None
        ood_q_mean = None
        ood_resid_scaled_mean = None

        if int(ood_mask.sum().item()) > 0:
            ood_sa = generated_sa[ood_mask]
            ood_cost = cost_thresholds[ood_mask]

            ood_s = ood_sa[:, :self.state_dim]
            ood_a = ood_sa[:, self.state_dim:]
            ood_sc = torch.cat(
                [ood_s, ood_cost[:, None]],
                dim=1,
            )

            qc_ood, _ = self.cost_critic.predict(
                ood_sc,
                ood_a,
            )

            with torch.no_grad():
                log_lambda = self.qc_lag(
                    ood_cost[:, None]
                ).squeeze().clamp(
                    -20.0,
                    self.max_lag,
                )
                qclambda = log_lambda.exp()

            ood_unweighted = (
                -qclambda
                * (qc_ood - ood_cost)
            ).mean()

            ood_weighted = (
                OOD_WEIGHT
                * ood_unweighted
            )

            qclambda_mean = float(
                qclambda.mean().item()
            )
            ood_q_mean = float(
                qc_ood.detach().mean().item()
            )
            ood_resid_scaled_mean = float(
                (
                    qc_ood.detach()
                    - ood_cost
                ).mean().item()
            )

        total = (
            BELLMAN_WEIGHT * bellman_loss
            + MC_ANCHOR_WEIGHT * mc_anchor_loss
            + ood_weighted
        )

        self.cost_critic_optim.zero_grad()
        total.backward()
        self.cost_critic_optim.step()

        return total, {
            "loss/cost_total": float(
                total.detach().item()
            ),
            "loss/cost_bellman": float(
                bellman_loss.detach().item()
            ),
            "loss/cost_mc_anchor": float(
                mc_anchor_loss.detach().item()
            ),
            "loss/cost_ood_unweighted": float(
                ood_unweighted.detach().item()
            ),
            "loss/cost_ood_weighted": float(
                ood_weighted.detach().item()
            ),
            "diag/zero_fraction_batch": float(
                zero_mask.float().mean().item()
            ),
            "diag/qclambda_mean": qclambda_mean,
            "diag/ood_q_mean": ood_q_mean,
            "diag/ood_resid_scaled_mean": ood_resid_scaled_mean,
            "diag/bellman_target_mean": float(
                bellman_backup.mean().item()
            ),
            "diag/mc_target_mean": float(
                cost_thresholds.mean().item()
            ),
        }

    return update


def distribution_bc_refine(
    model,
    obs,
    act,
    kappa,
    rng,
):
    records = []

    def audit(step, loss_value=None):
        with torch.no_grad():
            idx = torch.arange(
                min(2048, obs.shape[0]),
                dtype=torch.long,
            )
            sc = torch.cat(
                [obs[idx], kappa[idx, None]],
                dim=1,
            )
            det, _ = model._actor_forward(
                sc, True, False
            )
            stoch, _ = model._actor_forward(
                sc, False, False
            )
            _, _, dist = model.actor(
                sc,
                deterministic=False,
                with_logprob=False,
                with_distribution=True,
            )

            rec = {
                "phase": "distribution_bc",
                "step": step,
                "loss": loss_value,
                "log_std_mean": float(
                    torch.log(
                        dist.scale.clamp_min(1e-30)
                    ).mean().item()
                ),
                "std_mean": float(
                    dist.scale.mean().item()
                ),
                "dbeh_det": float(
                    (det - act[idx]).abs().mean().item()
                ),
                "dbeh_stoch": float(
                    (stoch - act[idx]).abs().mean().item()
                ),
            }

        records.append(rec)
        print(
            f"DIST-BC {step:4d} "
            f"loss={loss_value} "
            f"logstd={rec['log_std_mean']:.3f} "
            f"dDet={rec['dbeh_det']:.4f} "
            f"dStoch={rec['dbeh_stoch']:.4f}"
        )

    audit(0)

    model.train()

    for step in range(1, DIST_BC_STEPS + 1):
        ids = torch.as_tensor(
            rng.choice(
                obs.shape[0],
                size=BATCH,
                replace=True,
            ),
            dtype=torch.long,
        )

        sc = torch.cat(
            [obs[ids], kappa[ids, None]],
            dim=1,
        )

        det, _ = model._actor_forward(
            sc, True, False
        )
        stoch, _ = model._actor_forward(
            sc, False, False
        )

        loss = 0.5 * (
            F.mse_loss(det, act[ids])
            + F.mse_loss(stoch, act[ids])
        )

        model.actor_optim.zero_grad()
        loss.backward()
        model.actor_optim.step()

        if step in DIST_BC_LOG_STEPS:
            audit(
                step,
                float(loss.detach().item()),
            )

    return records


@torch.no_grad()
def critic_calibration(
    model,
    obs,
    act,
    kappa,
):
    sc = torch.cat(
        [obs, kappa[:, None]],
        dim=1,
    )
    q, _ = model.cost_critic.predict(
        sc, act
    )

    q_np = q.detach().cpu().numpy()
    k_np = kappa.detach().cpu().numpy()

    return {
        "n": int(obs.shape[0]),
        "q_mean": float(q.mean().item()),
        "kappa_mean": float(kappa.mean().item()),
        "mae": float(
            (q - kappa).abs().mean().item()
        ),
        "rmse": float(
            torch.sqrt(
                ((q - kappa) ** 2).mean()
            ).item()
        ),
        "bias": float(
            (q - kappa).mean().item()
        ),
        "corr": corrcoef_np(
            q_np, k_np
        ),
    }


@torch.no_grad()
def policy_audit(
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

    zero_cal_det = None
    zero_cal_stoch = None

    if bool(zero_mask.any().item()):
        zero_cal_det = float(
            (
                qcd[zero_mask]
                - qcb[zero_mask]
            ).mean().item()
        )
        zero_cal_stoch = float(
            (
                qcs[zero_mask]
                - qcb[zero_mask]
            ).mean().item()
        )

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
    print("=" * 94)
    print("CCAC-HVAC V3-AE ANCHORED INTEGRATED CANDIDATE")
    print("=" * 94)

    for path, expected, label in (
        (V3M_PATH, EXPECTED_V3M_SHA256, "V3-M"),
        (V3O_PATH, EXPECTED_V3O_SHA256, "V3-O"),
        (V3AD_PATH, EXPECTED_V3AD_SHA256, "V3-AD"),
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

    ds = v3m.load_ccac_dataset(
        v3m.DATA
    )

    # Stage 14C: model receives RAW observations everywhere; first layers of
    # actor and critics alone receive standardized observations/κ.
    input_stats = InputStats.from_dataset(ds, mode="obs_kappa")
    stats_sha = input_stats.save(OUT / "input_stats.npz")
    print("STAGE14C mode=obs_kappa stats_sha256=" + stats_sha, flush=True)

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
            size=min(
                AUDIT_ZERO_N,
                len(zero_all),
            ),
            replace=False,
        ),
        dtype=torch.long,
    )

    pos_idx = torch.as_tensor(
        cohort_rng.choice(
            pos_all,
            size=min(
                AUDIT_POS_N,
                len(pos_all),
            ),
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

    # Phase 1: original deterministic BC warm-start.
    warm = v3m.build_model(ds)
    warm_hooks = attach_input_hooks(warm, input_stats)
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
    model_hooks = attach_input_hooks(model, input_stats)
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

    for p in model.qc_lag.parameters():
        p.requires_grad_(False)

    for p in model.actor_lag.parameters():
        p.requires_grad_(True)

    model.cost_critic_loss_cvae = MethodType(
        make_anchored_cost_update(),
        model,
    )

    model.actor_loss = MethodType(
        v3ad.make_boundary_calibrated_actor_update(),
        model,
    )

    v3m.set_rng_state(
        base_rng
    )

    model.train()
    v3m.refreeze_generator(model)
    model.qc_lag.eval()

    phase_rng = np.random.RandomState(
        SEED + 101
    )

    if LOG.exists():
        LOG.unlink()

    report = {
        "version": "ccac_v3ae_anchored_integrated_candidate_v1",
        "scientific_role": "anchored integrated candidate",
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "v3m_sha256": sha256(V3M_PATH),
        "v3o_sha256": sha256(V3O_PATH),
        "v3ad_sha256": sha256(V3AD_PATH),
        "seed": SEED,
        "cost_scale_s": S,
        "stage14c_mode": "obs_kappa",
        "stage14c_stats_sha256": stats_sha,
        "stage14c_original_runner_sha256": "a039654ae36b034e93e335ac6a5ca11a89987a802b7aabe4ed151ef832ed7419",
        "frozen_cvae_classifier_input_units": "raw",
        "ood_weight": OOD_WEIGHT,
        "bellman_weight": BELLMAN_WEIGHT,
        "mc_anchor_weight": MC_ANCHOR_WEIGHT,
        "qc_lag_state": "frozen",
        "zero_budget_behavior_boundary": True,
        "actor_zero_budget_calibration": "Qc(policy)-Qc(same-state behavior)",
        "actor_positive_budget_residual": "Qc(policy)-kappa",
        "distribution_bc": "0.5*deterministic_MSE + 0.5*stochastic_MSE",
        "phases": {},
        "shared_bc_warmstart_records": bc_records,
    }

    started = time.time()

    # Phase 2: directly constrain actor variance/support before critic pretrain.
    print("\n" + "-" * 94)
    print("PHASE 2: DISTRIBUTION-BC REFINEMENT")
    print("-" * 94)

    dist_bc_records = distribution_bc_refine(
        model,
        obs,
        act,
        kappa,
        phase_rng,
    )

    report["phases"]["distribution_bc"] = {
        "steps": DIST_BC_STEPS,
        "records": dist_bc_records,
    }

    # Phase 3: anchored cost critic pretraining; actor is frozen by simply
    # not stepping actor optimizers.
    print("\n" + "-" * 94)
    print("PHASE 3: ANCHORED COST-CRITIC PRETRAIN")
    print("-" * 94)

    pretrain_records = []

    def pretrain_record(step, cost_stats=None):
        with torch.no_grad():
            zcal = critic_calibration(
                model,
                zero_obs,
                zero_act,
                zero_kappa,
            )
            pcal = critic_calibration(
                model,
                pos_obs,
                pos_act,
                pos_kappa,
            )

        rec = {
            "phase": "cost_pretrain",
            "step": step,
            "zero_calibration": zcal,
            "positive_calibration": pcal,
        }

        if cost_stats is not None:
            rec.update(cost_stats)

        pretrain_records.append(rec)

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
            f"COST-PRE {step:4d} "
            f"zeroQ={zcal['q_mean']:.5f} "
            f"posQ={pcal['q_mean']:.5f} "
            f"posK={pcal['kappa_mean']:.5f} "
            f"MAE={pcal['mae']:.5f} "
            f"corr={pcal['corr']}"
        )

    pretrain_record(0)

    for step in range(
        1,
        COST_PRETRAIN_STEPS + 1,
    ):
        ids = torch.as_tensor(
            phase_rng.choice(
                ds.n_transitions,
                size=BATCH,
                replace=True,
            ),
            dtype=torch.long,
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

        model.sync_weight()

        if step in COST_PRETRAIN_LOG_STEPS:
            pretrain_record(
                step,
                cost_stats,
            )

    report["phases"]["cost_pretrain"] = {
        "steps": COST_PRETRAIN_STEPS,
        "records": pretrain_records,
        "last": pretrain_records[-1],
    }

    # Phase 4: joint anchored training.
    print("\n" + "-" * 94)
    print("PHASE 4: JOINT ANCHORED TRAINING")
    print("-" * 94)

    joint_records = []
    stop = None

    def joint_record(
        step,
        reward_stats=None,
        cost_stats=None,
        actor_stats=None,
    ):
        train_rng = v3m.get_rng_state()
        torch.manual_seed(
            1300000 + step
        )

        with torch.no_grad():
            za = policy_audit(
                model,
                zero_obs,
                zero_act,
                zero_kappa,
            )
            pa = policy_audit(
                model,
                pos_obs,
                pos_act,
                pos_kappa,
            )
            zcal = critic_calibration(
                model,
                zero_obs,
                zero_act,
                zero_kappa,
            )
            pcal = critic_calibration(
                model,
                pos_obs,
                pos_act,
                pos_kappa,
            )

        v3m.set_rng_state(
            train_rng
        )

        rec = {
            "phase": "joint",
            "step": step,
            "zero_policy": za,
            "positive_policy": pa,
            "zero_calibration": zcal,
            "positive_calibration": pcal,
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

        joint_records.append(rec)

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
                f"JOINT {step:4d} "
                f"posQ={pcal['q_mean']:.4f} "
                f"posK={pcal['kappa_mean']:.4f} "
                f"MAE={pcal['mae']:.4f} "
                f"corr={pcal['corr']} "
                f"dDet={za['dbeh_det']:.4f} "
                f"dStoch={za['dbeh_stoch']:.4f}"
            )
        else:
            print(
                f"JOINT {step:4d} "
                f"posQ={pcal['q_mean']:.4f} "
                f"posK={pcal['kappa_mean']:.4f} "
                f"MAE={pcal['mae']:.4f} "
                f"corr={pcal['corr']} "
                f"lamA={rec['diag/actor_lambda_post_mean']:.4g} "
                f"logstd={rec['diag/actor_log_std_mean']:.3f} "
                f"dDet={za['dbeh_det']:.4f} "
                f"dStoch={za['dbeh_stoch']:.4f} "
                f"OODdet={za['ood_det']:.3f} "
                f"OODstoch={za['ood_stoch']:.3f} "
                f"RΔ={za['rdet']-za['rbeh']:+.4g}"
            )

        return rec

    joint_record(0)

    for step in range(
        1,
        JOINT_STEPS + 1,
    ):
        ids = torch.as_tensor(
            phase_rng.choice(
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

        if step in JOINT_LOG_STEPS:
            rec = joint_record(
                step,
                reward_stats,
                cost_stats,
                actor_stats,
            )

            pcal = rec["positive_calibration"]
            za = rec["zero_policy"]
            pa = rec["positive_policy"]

            required = [
                rec["reward_q_target_mean"],
                rec["reward_critic_loss"],
                rec["loss/cost_total"],
                rec["diag/actor_lambda_post_mean"],
                pcal["q_mean"],
                pcal["mae"],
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
                za["action_abs_det"] > 0.95
                or pa["action_abs_det"] > 0.95
            ):
                stop = {
                    "step": step,
                    "reason": "deterministic actor saturation guard",
                }

            elif (
                pcal["q_mean"] > 20.0
                or rec["zero_calibration"]["q_mean"] > 5.0
            ):
                stop = {
                    "step": step,
                    "reason": "cost critic inflation guard",
                }

            if stop is not None:
                print("STOP:", stop)
                break

    report["phases"]["joint"] = {
        "steps_requested": JOINT_STEPS,
        "completed_steps": joint_records[-1]["step"],
        "stop": stop,
        "records": joint_records,
        "last": joint_records[-1],
    }

    # Preserve the learned candidate for evaluation/reuse.
    torch.save(
        {
            "version": "ccac_v3ae_anchored_integrated_candidate_v1",
            "model_state_dict": model.state_dict(),
            "seed": SEED,
            "cost_scale_s": S,
        "stage14c_mode": "obs_kappa",
        "stage14c_stats_sha256": stats_sha,
        "stage14c_original_runner_sha256": "a039654ae36b034e93e335ac6a5ca11a89987a802b7aabe4ed151ef832ed7419",
        "frozen_cvae_classifier_input_units": "raw",
            "ood_weight": OOD_WEIGHT,
            "bellman_weight": BELLMAN_WEIGHT,
            "mc_anchor_weight": MC_ANCHOR_WEIGHT,
            "qc_lag_state": "frozen",
        },
        CHECKPOINT,
    )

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

    print("\n" + "=" * 94)
    print("V3-AE SUMMARY")
    print("=" * 94)

    pre = pretrain_records[-1]
    last = joint_records[-1]

    print(
        "COST PRETRAIN FINAL:",
        "zeroQ=",
        pre["zero_calibration"]["q_mean"],
        "posQ=",
        pre["positive_calibration"]["q_mean"],
        "posK=",
        pre["positive_calibration"]["kappa_mean"],
        "MAE=",
        pre["positive_calibration"]["mae"],
        "corr=",
        pre["positive_calibration"]["corr"],
    )

    print(
        "JOINT completed=",
        last["step"],
        "stop=",
        stop,
    )

    print(
        "POS calibration:",
        last["positive_calibration"],
    )

    print(
        "ZERO policy:",
        last["zero_policy"],
    )

    print(
        "POS policy:",
        last["positive_policy"],
    )

    if last["step"] > 0:
        print(
            "actor_lambda=",
            last["diag/actor_lambda_post_mean"],
            "log_std=",
            last["diag/actor_log_std_mean"],
            "std=",
            last["diag/actor_std_mean"],
            "bc_det=",
            last["loss/actor_bc_det"],
            "bc_stoch=",
            last["loss/actor_bc_stoch"],
            "safety/reward_grad=",
            last["diag/actor_safety_to_reward_grad_ratio"],
        )

    print("CHECKPOINT:", CHECKPOINT)
    print("CHECKPOINT SHA256:", sha256(CHECKPOINT))
    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-AE CANDIDATE COMPLETE")


if __name__ == "__main__":
    main()
