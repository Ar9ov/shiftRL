#!/usr/bin/env python3
"""
CCAC-HVAC V3-Z: same-cohort stochastic-policy audit.

Why
---
V3-Y logs compared:
- deterministic policy diagnostics on a fixed audit cohort
against
- stochastic policy residuals on the current random training batch.

Those are not directly comparable because the kappa distributions differ.
V3-Z reruns ONLY the intended V3-Y treatment for 100 steps and, at each
checkpoint, evaluates deterministic and stochastic actions on the SAME
fixed cohort.

It also measures:
- pre-tanh Gaussian log_std / std
- stochastic vs deterministic action distance to behavior
- classifier OOD on same states/kappa
- Qc-kappa residual distributions
- positive-residual fraction
- lambda(kappa)-weighted residual
- lambda/residual correlation
- kappa-quartile conditional residuals

Setup
-----
- actor safety residual restored to source units (x288)
- actor_lag adaptive using source-unit residual (x288)
- qc_lag frozen
- cost-critic OOD weight = 1/288
- normalized ongoing BC alpha=1.0
- same 2000-step BC warm-start
- 100 RL steps only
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
import run_ccac_v3v_scale_consistent_ood_weight as v3v
import run_ccac_v3y_actorlag_residual_unit_audit as v3y

ROOT = Path(__file__).resolve().parents[1]

V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"
V3O_PATH = Path(__file__).resolve().parent / "run_ccac_v3o_ongoing_bc_actor_pilot.py"
V3V_PATH = Path(__file__).resolve().parent / "run_ccac_v3v_scale_consistent_ood_weight.py"
V3Y_PATH = Path(__file__).resolve().parent / "run_ccac_v3y_actorlag_residual_unit_audit.py"

OUT = ROOT / "results/ccac_v3z_same_cohort_stochastic_audit_v1"
REPORT = OUT / "audit_report.json"
LOG = OUT / "audit_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"

EXPECTED_V3M_SHA256 = "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
EXPECTED_V3O_SHA256 = "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
EXPECTED_V3V_SHA256 = "97d2806f4157a0d90ae4428becbaacd732696d7b05f6bb3bc80633341b425ad9"
EXPECTED_V3Y_SHA256 = "a13e2d5d5c11c2243ceb296df645b66abe2697c695ce90411f70849c1a7af486"

SEED = 0
BATCH = 512
STEPS = 100
AUDIT_N = 2048
MC_DRAWS = 8
LOG_STEPS = {0,1,5,10,25,50,75,100}

BC_STEPS = 2000
ALPHA = 1.0

S = 1.0 / 288.0
SOURCE_RESIDUAL_SCALE = 1.0 / S
OOD_WEIGHT = S
COST_CRITIC_LR = 1e-4
ACTOR_LAG_LR = 1e-4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def qstats(x: torch.Tensor):
    x = x.detach().reshape(-1).float().cpu()
    qs = torch.quantile(
        x,
        torch.tensor([0.01, 0.10, 0.50, 0.90, 0.99]),
    )
    return {
        "mean": float(x.mean().item()),
        "p01": float(qs[0].item()),
        "p10": float(qs[1].item()),
        "p50": float(qs[2].item()),
        "p90": float(qs[3].item()),
        "p99": float(qs[4].item()),
        "min": float(x.min().item()),
        "max": float(x.max().item()),
    }


def corrcoef(x: torch.Tensor, y: torch.Tensor):
    x = x.detach().reshape(-1).float()
    y = y.detach().reshape(-1).float()
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt((x * x).mean() * (y * y).mean())
    if float(denom.item()) <= 1e-12:
        return None
    return float(((x * y).mean() / denom).item())


@torch.no_grad()
def same_cohort_audit(
    model,
    observations,
    behavior_actions,
    kappas,
    mc_draws=MC_DRAWS,
):
    sc = torch.cat(
        [observations, kappas[:, None]],
        dim=1,
    )

    # Gaussian parameters from the exact CCAC actor.
    _, _, dist = model.actor(
        sc,
        deterministic=False,
        with_logprob=False,
        with_distribution=True,
    )
    mu_pre = dist.loc
    std_pre = dist.scale
    log_std = torch.log(std_pre.clamp_min(1e-30))

    det_action, _ = model._actor_forward(
        sc,
        True,
        False,
    )
    qc_det, _ = model.cost_critic.predict(
        sc,
        det_action,
    )
    det_resid = qc_det - kappas

    det_sac = torch.cat(
        [
            observations,
            det_action,
            kappas[:, None],
        ],
        dim=1,
    )
    det_ood = (
        model.classifier.predict(
            det_sac,
            model.ood_threshold,
        )
        == 1
    )

    log_lambda = model.actor_lag(
        kappas[:, None]
    ).squeeze().clamp(
        -20.0,
        model.max_lag,
    )
    lambdas = log_lambda.exp()

    det_weighted_resid = (
        lambdas * det_resid
    )

    stochastic_resids = []
    stochastic_action_diffs = []
    stochastic_action_abs = []
    stochastic_ood = []
    stochastic_qc = []

    for _ in range(mc_draws):
        a_stoch, _ = model._actor_forward(
            sc,
            False,
            False,
        )
        qc_stoch, _ = model.cost_critic.predict(
            sc,
            a_stoch,
        )
        resid = qc_stoch - kappas

        sac = torch.cat(
            [
                observations,
                a_stoch,
                kappas[:, None],
            ],
            dim=1,
        )
        ood = (
            model.classifier.predict(
                sac,
                model.ood_threshold,
            )
            == 1
        )

        stochastic_resids.append(resid)
        stochastic_qc.append(qc_stoch)
        stochastic_action_diffs.append(
            (a_stoch - behavior_actions)
            .abs()
            .mean(dim=1)
        )
        stochastic_action_abs.append(
            a_stoch.abs().mean(dim=1)
        )
        stochastic_ood.append(
            ood.float()
        )

    stoch_resid = torch.stack(
        stochastic_resids,
        dim=0,
    )
    stoch_qc = torch.stack(
        stochastic_qc,
        dim=0,
    )
    stoch_diff = torch.stack(
        stochastic_action_diffs,
        dim=0,
    )
    stoch_abs = torch.stack(
        stochastic_action_abs,
        dim=0,
    )
    stoch_ood = torch.stack(
        stochastic_ood,
        dim=0,
    )

    lambda_mc = lambdas[None, :].expand_as(
        stoch_resid
    )
    weighted_mc = (
        lambda_mc * stoch_resid
    )

    # Per-state MC means remove sampling noise before lambda correlation.
    stoch_resid_state_mean = (
        stoch_resid.mean(dim=0)
    )

    # Kappa quartiles on the fixed cohort.
    q_edges = torch.quantile(
        kappas,
        torch.tensor(
            [0.0, 0.25, 0.50, 0.75, 1.0],
            device=kappas.device,
        ),
    )

    strata = []
    for i in range(4):
        lo = q_edges[i]
        hi = q_edges[i + 1]
        if i < 3:
            mask = (
                (kappas >= lo)
                & (kappas < hi)
            )
        else:
            mask = (
                (kappas >= lo)
                & (kappas <= hi)
            )

        if int(mask.sum().item()) == 0:
            continue

        sr = stoch_resid[:, mask]
        dr = det_resid[mask]
        lm = lambdas[mask]

        strata.append(
            {
                "quartile": i + 1,
                "n": int(mask.sum().item()),
                "kappa_min": float(
                    kappas[mask].min().item()
                ),
                "kappa_max": float(
                    kappas[mask].max().item()
                ),
                "kappa_mean": float(
                    kappas[mask].mean().item()
                ),
                "lambda_mean": float(
                    lm.mean().item()
                ),
                "det_resid_mean": float(
                    dr.mean().item()
                ),
                "det_positive_fraction": float(
                    (dr > 0)
                    .float()
                    .mean()
                    .item()
                ),
                "stoch_resid_mean": float(
                    sr.mean().item()
                ),
                "stoch_positive_fraction": float(
                    (sr > 0)
                    .float()
                    .mean()
                    .item()
                ),
            }
        )

    return {
        "audit_n": int(observations.shape[0]),
        "mc_draws": int(mc_draws),
        "kappa": qstats(kappas),
        "lambda": qstats(lambdas),
        "pre_tanh_mu": qstats(mu_pre),
        "pre_tanh_log_std": qstats(log_std),
        "pre_tanh_std": qstats(std_pre),
        "log_std_dim_means": [
            float(x)
            for x in log_std.mean(dim=0).cpu()
        ],
        "std_dim_means": [
            float(x)
            for x in std_pre.mean(dim=0).cpu()
        ],
        "det_action_mean_abs": float(
            det_action.abs().mean().item()
        ),
        "det_action_behavior_l1": float(
            (det_action - behavior_actions)
            .abs()
            .mean()
            .item()
        ),
        "det_action_sat_fraction": float(
            (det_action.abs() > 0.99)
            .float()
            .mean()
            .item()
        ),
        "det_classifier_ood_fraction": float(
            det_ood.float().mean().item()
        ),
        "det_qc": qstats(qc_det),
        "det_residual": qstats(det_resid),
        "det_positive_fraction": float(
            (det_resid > 0)
            .float()
            .mean()
            .item()
        ),
        "det_lambda_weighted_residual_mean": float(
            det_weighted_resid.mean().item()
        ),
        "det_lambda_residual_corr": corrcoef(
            lambdas,
            det_resid,
        ),
        "stoch_action_mean_abs": float(
            stoch_abs.mean().item()
        ),
        "stoch_action_behavior_l1": float(
            stoch_diff.mean().item()
        ),
        "stoch_action_behavior_l1_quantiles": qstats(
            stoch_diff
        ),
        "stoch_classifier_ood_fraction": float(
            stoch_ood.mean().item()
        ),
        "stoch_qc": qstats(stoch_qc),
        "stoch_residual": qstats(stoch_resid),
        "stoch_positive_fraction": float(
            (stoch_resid > 0)
            .float()
            .mean()
            .item()
        ),
        "stoch_lambda_weighted_residual_mean": float(
            weighted_mc.mean().item()
        ),
        "stoch_lambda_residual_corr_state_mean": corrcoef(
            lambdas,
            stoch_resid_state_mean,
        ),
        "stoch_minus_det_residual_mean": float(
            (
                stoch_resid.mean()
                - det_resid.mean()
            ).item()
        ),
        "kappa_quartiles": strata,
    }


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-Z SAME-COHORT STOCHASTIC-POLICY AUDIT")
    print("=" * 88)

    for path, expected, label in (
        (V3M_PATH, EXPECTED_V3M_SHA256, "V3-M"),
        (V3O_PATH, EXPECTED_V3O_SHA256, "V3-O"),
        (V3V_PATH, EXPECTED_V3V_SHA256, "V3-V"),
        (V3Y_PATH, EXPECTED_V3Y_SHA256, "V3-Y"),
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

    for p in model.actor_lag.parameters():
        p.requires_grad_(True)

    model.actor_lag_optim = torch.optim.Adam(
        model.actor_lag.parameters(),
        lr=ACTOR_LAG_LR,
    )

    model.cost_critic_loss_cvae = MethodType(
        v3v.make_weighted_cost_update(
            OOD_WEIGHT
        ),
        model,
    )

    model.actor_loss = MethodType(
        v3y.make_actor_update(
            True,
            SOURCE_RESIDUAL_SCALE,
        ),
        model,
    )

    v3m.set_rng_state(base_rng)

    model.train()
    v3m.refreeze_generator(model)
    model.qc_lag.eval()

    batch_rng = np.random.RandomState(
        SEED + 101
    )

    trajectory = []

    def record(step, actor_stats=None):
        # Fix audit RNG so MC comparisons across checkpoints use
        # reproducible sampling without changing training RNG afterward.
        train_rng = v3m.get_rng_state()

        torch.manual_seed(
            100000 + step
        )
        audit = same_cohort_audit(
            model,
            audit_obs,
            audit_act,
            audit_kappa,
            MC_DRAWS,
        )

        v3m.set_rng_state(
            train_rng
        )

        rec = {
            "step": step,
            "same_cohort": audit,
        }
        if actor_stats is not None:
            rec["training_actor_stats"] = actor_stats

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
            f"logstd={audit['pre_tanh_log_std']['mean']:.4g} "
            f"std={audit['pre_tanh_std']['mean']:.4g} "
            f"dBeh_det={audit['det_action_behavior_l1']:.4f} "
            f"dBeh_stoch={audit['stoch_action_behavior_l1']:.4f} "
            f"OODdet={audit['det_classifier_ood_fraction']:.3f} "
            f"OODstoch={audit['stoch_classifier_ood_fraction']:.3f} "
            f"Rdet={audit['det_residual']['mean']:+.4g} "
            f"Rstoch={audit['stoch_residual']['mean']:+.4g} "
            f"P+det={audit['det_positive_fraction']:.3f} "
            f"P+stoch={audit['stoch_positive_fraction']:.3f} "
            f"lam={audit['lambda']['mean']:.4g}"
        )

    if LOG.exists():
        LOG.unlink()

    print("\n" + "-" * 88)
    print("BRANCH: intended_source_unit_actor_and_actor_lag")
    print("-" * 88)

    record(0)

    started = time.time()

    for step in range(1, STEPS + 1):
        ids = torch.as_tensor(
            batch_rng.choice(
                ds.n_transitions,
                size=BATCH,
                replace=True,
            ),
            dtype=torch.long,
        )

        model.critic_loss_vanilla(
            obs[ids],
            next_obs[ids],
            act[ids],
            reward[ids],
            kappa[ids],
            next_kappa[ids],
            done[ids],
        )

        model.cost_critic_loss_cvae(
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
            record(
                step,
                actor_stats,
            )

    report = {
        "version": "ccac_v3z_same_cohort_stochastic_audit_v1",
        "scientific_role": "same-cohort deterministic-vs-stochastic policy audit",
        "v3m_kernel_sha256": sha256(V3M_PATH),
        "v3o_kernel_sha256": sha256(V3O_PATH),
        "v3v_kernel_sha256": sha256(V3V_PATH),
        "v3y_kernel_sha256": sha256(V3Y_PATH),
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "seed": SEED,
        "steps": STEPS,
        "audit_n": AUDIT_N,
        "mc_draws": MC_DRAWS,
        "cost_scale_s": S,
        "actor_residual_scale": SOURCE_RESIDUAL_SCALE,
        "actor_lag_residual_scale": SOURCE_RESIDUAL_SCALE,
        "ood_weight": OOD_WEIGHT,
        "qc_lag_state": "frozen",
        "actor_lag_lr": ACTOR_LAG_LR,
        "elapsed_seconds": time.time() - started,
        "shared_bc_warmstart_records": bc_records,
        "trajectory": trajectory,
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

    print("\n" + "=" * 88)
    print("V3-Z SUMMARY")
    print("=" * 88)

    x = trajectory[-1]["same_cohort"]

    print(
        "final log_std mean=",
        x["pre_tanh_log_std"]["mean"],
        "std mean=",
        x["pre_tanh_std"]["mean"],
    )
    print(
        "det dBeh=",
        x["det_action_behavior_l1"],
        "stoch dBeh=",
        x["stoch_action_behavior_l1"],
    )
    print(
        "det OOD=",
        x["det_classifier_ood_fraction"],
        "stoch OOD=",
        x["stoch_classifier_ood_fraction"],
    )
    print(
        "det residual=",
        x["det_residual"]["mean"],
        "P+=",
        x["det_positive_fraction"],
    )
    print(
        "stoch residual=",
        x["stoch_residual"]["mean"],
        "P+=",
        x["stoch_positive_fraction"],
    )
    print(
        "lambda mean=",
        x["lambda"]["mean"],
        "weighted stoch residual=",
        x["stoch_lambda_weighted_residual_mean"],
        "lambda-residual corr=",
        x["stoch_lambda_residual_corr_state_mean"],
    )

    print("KAPPA QUARTILES:")
    for row in x["kappa_quartiles"]:
        print(row)

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-Z AUDIT COMPLETE")


if __name__ == "__main__":
    main()
