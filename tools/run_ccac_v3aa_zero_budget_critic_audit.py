#!/usr/bin/env python3
"""
CCAC-HVAC V3-AA: zero-budget action-conditioned critic audit.

Purpose
-------
The dataset provenance check showed:
- 58,769 / 73,728 transitions have exact kappa=0.
- every exact-zero-kappa row has cost=0 and next_kappa=0.
- zero-row recursion error is exactly 0.

Official CCAC uses Softplus for every cost-Q head, so Qc>0 for finite logits.
However, strict positivity alone does NOT prove it is causing the observed
~0.1 cost values at kappa=0, because Softplus can approach zero arbitrarily.

This audit answers the decisive question:
On SAME fixed zero-kappa states, what does the trained cost critic predict for:
  1) dataset behavior action
  2) deterministic policy action
  3) stochastic policy actions

It also records raw pre-Softplus logits.

Interpretation
--------------
A) behavior Q at kappa=0 ~ 0, but policy Q much higher:
   => representation can fit zero; policy/OOD support is the main issue.

B) behavior Q at kappa=0 itself remains materially > 0:
   => critic objective/parameterization cannot fit the dominant zero regime
      well enough under current training.

C) raw logits very negative while Q is tiny:
   => strict Softplus positivity is only a negligible numerical floor.

D) raw logits modest (e.g. around -1 to -3) and Q ~ 0.1:
   => this is not an asymptotic Softplus floor; optimization/OOD pressure is
      keeping zero-budget behavior values elevated.

Setup reproduces the intended corrected V3-Y treatment for 100 RL updates:
- cost critic OOD weight = 1/288
- actor safety residual in source units (x288)
- actor_lag source-unit residual (x288), lr=1e-4
- qc_lag frozen
- normalized ongoing BC alpha=1
- cost critic lr=1e-4
- same BC warm-start
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

import run_ccac_v3m_cost_lr_actor_pilot as v3m
import run_ccac_v3o_ongoing_bc_actor_pilot as v3o
import run_ccac_v3v_scale_consistent_ood_weight as v3v
import run_ccac_v3y_actorlag_residual_unit_audit as v3y

ROOT = Path(__file__).resolve().parents[1]

V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"
V3O_PATH = Path(__file__).resolve().parent / "run_ccac_v3o_ongoing_bc_actor_pilot.py"
V3V_PATH = Path(__file__).resolve().parent / "run_ccac_v3v_scale_consistent_ood_weight.py"
V3Y_PATH = Path(__file__).resolve().parent / "run_ccac_v3y_actorlag_residual_unit_audit.py"

OUT = ROOT / "results/ccac_v3aa_zero_budget_critic_audit_v1"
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
LOG_STEPS = {0, 25, 50, 75, 100}

BC_STEPS = 2000
ALPHA = 1.0

S = 1.0 / 288.0
SOURCE_RESIDUAL_SCALE = 1.0 / S
OOD_WEIGHT = S

COST_CRITIC_LR = 1e-4
ACTOR_LAG_LR = 1e-4

ZERO_N = 2048
POS_N = 2048
MC_DRAWS = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stats(x: torch.Tensor):
    x = x.detach().reshape(-1).float().cpu()
    q = torch.quantile(
        x,
        torch.tensor([0.01, 0.10, 0.50, 0.90, 0.99]),
    )
    return {
        "mean": float(x.mean().item()),
        "p01": float(q[0].item()),
        "p10": float(q[1].item()),
        "p50": float(q[2].item()),
        "p90": float(q[3].item()),
        "p99": float(q[4].item()),
        "min": float(x.min().item()),
        "max": float(x.max().item()),
    }


@torch.no_grad()
def critic_raw_and_min_q(model, sc, action):
    data = torch.cat([sc, action], dim=-1)
    raw_heads = torch.stack(
        [torch.squeeze(net(data), -1) for net in model.cost_critic.q_nets],
        dim=0,
    )
    q_heads = F.softplus(raw_heads)
    min_q, winner = q_heads.min(dim=0)
    raw_winner = raw_heads.gather(
        0,
        winner.unsqueeze(0),
    ).squeeze(0)
    return min_q, raw_winner, raw_heads, q_heads


@torch.no_grad()
def classifier_ood_fraction(model, obs, action, kappa):
    sac = torch.cat(
        [obs, action, kappa[:, None]],
        dim=1,
    )
    return float(
        (
            model.classifier.predict(
                sac,
                model.ood_threshold,
            )
            == 1
        )
        .float()
        .mean()
        .item()
    )


@torch.no_grad()
def action_mode_metrics(
    model,
    obs,
    behavior_action,
    kappa,
    mode,
    mc_draws=MC_DRAWS,
):
    sc = torch.cat(
        [obs, kappa[:, None]],
        dim=1,
    )

    if mode == "behavior":
        actions = [behavior_action]
    elif mode == "deterministic":
        a, _ = model._actor_forward(
            sc,
            True,
            False,
        )
        actions = [a]
    elif mode == "stochastic":
        actions = []
        for _ in range(mc_draws):
            a, _ = model._actor_forward(
                sc,
                False,
                False,
            )
            actions.append(a)
    else:
        raise ValueError(mode)

    q_all = []
    raw_all = []
    resid_all = []
    dbeh_all = []
    abs_all = []
    ood_all = []

    for a in actions:
        q, raw_winner, _, _ = critic_raw_and_min_q(
            model,
            sc,
            a,
        )

        q_all.append(q)
        raw_all.append(raw_winner)
        resid_all.append(q - kappa)
        dbeh_all.append(
            (a - behavior_action)
            .abs()
            .mean(dim=1)
        )
        abs_all.append(
            a.abs().mean(dim=1)
        )
        ood_all.append(
            torch.tensor(
                classifier_ood_fraction(
                    model,
                    obs,
                    a,
                    kappa,
                ),
                dtype=torch.float32,
            )
        )

    q_all = torch.stack(q_all, dim=0)
    raw_all = torch.stack(raw_all, dim=0)
    resid_all = torch.stack(resid_all, dim=0)
    dbeh_all = torch.stack(dbeh_all, dim=0)
    abs_all = torch.stack(abs_all, dim=0)
    ood_mean = float(torch.stack(ood_all).mean().item())

    return {
        "q_min": stats(q_all),
        "raw_winner": stats(raw_all),
        "residual": stats(resid_all),
        "positive_residual_fraction": float(
            (resid_all > 0)
            .float()
            .mean()
            .item()
        ),
        "action_behavior_l1": float(
            dbeh_all.mean().item()
        ),
        "action_mean_abs": float(
            abs_all.mean().item()
        ),
        "classifier_ood_fraction": ood_mean,
        "q_le_1e-6_fraction": float(
            (q_all <= 1e-6)
            .float()
            .mean()
            .item()
        ),
        "q_le_1e-4_fraction": float(
            (q_all <= 1e-4)
            .float()
            .mean()
            .item()
        ),
        "q_le_1e-3_fraction": float(
            (q_all <= 1e-3)
            .float()
            .mean()
            .item()
        ),
    }


@torch.no_grad()
def cohort_audit(
    model,
    zero_obs,
    zero_act,
    zero_kappa,
    pos_obs,
    pos_act,
    pos_kappa,
):
    out = {
        "zero": {},
        "positive": {},
    }

    for mode in (
        "behavior",
        "deterministic",
        "stochastic",
    ):
        out["zero"][mode] = action_mode_metrics(
            model,
            zero_obs,
            zero_act,
            zero_kappa,
            mode,
        )
        out["positive"][mode] = action_mode_metrics(
            model,
            pos_obs,
            pos_act,
            pos_kappa,
            mode,
        )

    out["zero"]["n"] = int(
        zero_obs.shape[0]
    )
    out["positive"]["n"] = int(
        pos_obs.shape[0]
    )

    return out


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-AA ZERO-BUDGET ACTION-CONDITIONED CRITIC AUDIT")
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

    zero_idx_all = torch.where(
        kappa == 0
    )[0].cpu().numpy()

    pos_idx_all = torch.where(
        kappa > 0
    )[0].cpu().numpy()

    cohort_rng = np.random.RandomState(20261103)

    zero_idx = torch.as_tensor(
        cohort_rng.choice(
            zero_idx_all,
            size=min(ZERO_N, len(zero_idx_all)),
            replace=False,
        ),
        dtype=torch.long,
    )

    pos_idx = torch.as_tensor(
        cohort_rng.choice(
            pos_idx_all,
            size=min(POS_N, len(pos_idx_all)),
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

    # BC audit uses a balanced representative cohort only for logging.
    bc_idx = torch.cat(
        [zero_idx[:1024], pos_idx[:1024]],
        dim=0,
    )
    bc_obs = obs[bc_idx]
    bc_act = act[bc_idx]
    bc_kappa = kappa[bc_idx]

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
    v3o.BC_LOG_STEPS = {
        0, 1, 100, 500, 1000, 2000
    }

    if BC_LOG.exists():
        BC_LOG.unlink()

    bc_records = v3o.bc_warmstart(
        warm,
        obs,
        act,
        kappa,
        bc_obs,
        bc_act,
        bc_kappa,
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

    def record(step):
        train_rng = v3m.get_rng_state()

        # Reproducible MC sampling without perturbing training RNG.
        torch.manual_seed(
            500000 + step
        )

        audit = cohort_audit(
            model,
            zero_obs,
            zero_act,
            zero_kappa,
            pos_obs,
            pos_act,
            pos_kappa,
        )

        v3m.set_rng_state(
            train_rng
        )

        with torch.no_grad():
            zero_sc = torch.cat(
                [
                    zero_obs,
                    zero_kappa[:, None],
                ],
                dim=1,
            )
            pos_sc = torch.cat(
                [
                    pos_obs,
                    pos_kappa[:, None],
                ],
                dim=1,
            )

            zero_lambda = (
                model.actor_lag(
                    zero_kappa[:, None]
                )
                .squeeze()
                .clamp(
                    -20.0,
                    model.max_lag,
                )
                .exp()
            )

            pos_lambda = (
                model.actor_lag(
                    pos_kappa[:, None]
                )
                .squeeze()
                .clamp(
                    -20.0,
                    model.max_lag,
                )
                .exp()
            )

        rec = {
            "step": step,
            "zero_lambda": stats(
                zero_lambda
            ),
            "positive_lambda": stats(
                pos_lambda
            ),
            "audit": audit,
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

        z = audit["zero"]
        p = audit["positive"]

        print(
            f"{step:4d} "
            f"ZERO "
            f"Qbeh={z['behavior']['q_min']['mean']:.6g} "
            f"Qdet={z['deterministic']['q_min']['mean']:.6g} "
            f"Qstoch={z['stochastic']['q_min']['mean']:.6g} "
            f"rawBeh={z['behavior']['raw_winner']['mean']:.4g} "
            f"rawDet={z['deterministic']['raw_winner']['mean']:.4g} "
            f"OODbeh={z['behavior']['classifier_ood_fraction']:.3f} "
            f"OODdet={z['deterministic']['classifier_ood_fraction']:.3f} "
            f"OODstoch={z['stochastic']['classifier_ood_fraction']:.3f} "
            f"lam0={rec['zero_lambda']['mean']:.4g}"
        )

        print(
            f"     POS "
            f"kappa_mean={float(pos_kappa.mean().item()):.6g} "
            f"Qbeh={p['behavior']['q_min']['mean']:.6g} "
            f"Qdet={p['deterministic']['q_min']['mean']:.6g} "
            f"Qstoch={p['stochastic']['q_min']['mean']:.6g} "
            f"resBeh={p['behavior']['residual']['mean']:+.6g} "
            f"lam={rec['positive_lambda']['mean']:.4g}"
        )

    if LOG.exists():
        LOG.unlink()

    print("\n" + "-" * 88)
    print("SINGLE BRANCH: corrected V3-Y treatment")
    print("-" * 88)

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

        model.actor_loss(
            obs[ids],
            kappa[ids],
            act[ids],
        )

        model.sync_weight()

        if step in LOG_STEPS:
            record(step)

    report = {
        "version": "ccac_v3aa_zero_budget_critic_audit_v1",
        "scientific_role": "zero-budget behavior-vs-policy cost-critic audit",
        "v3m_kernel_sha256": sha256(V3M_PATH),
        "v3o_kernel_sha256": sha256(V3O_PATH),
        "v3v_kernel_sha256": sha256(V3V_PATH),
        "v3y_kernel_sha256": sha256(V3Y_PATH),
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "seed": SEED,
        "steps": STEPS,
        "zero_dataset_count": int(
            len(zero_idx_all)
        ),
        "positive_dataset_count": int(
            len(pos_idx_all)
        ),
        "zero_cohort_n": int(
            zero_idx.shape[0]
        ),
        "positive_cohort_n": int(
            pos_idx.shape[0]
        ),
        "mc_draws": MC_DRAWS,
        "cost_scale_s": S,
        "ood_weight": OOD_WEIGHT,
        "actor_residual_scale": SOURCE_RESIDUAL_SCALE,
        "actor_lag_residual_scale": SOURCE_RESIDUAL_SCALE,
        "qc_lag_state": "frozen",
        "elapsed_seconds": (
            time.time() - started
        ),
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
    print("V3-AA SUMMARY")
    print("=" * 88)

    x = trajectory[-1]
    z = x["audit"]["zero"]
    p = x["audit"]["positive"]

    print(
        "ZERO kappa behavior Q=",
        z["behavior"]["q_min"]["mean"],
        "raw=",
        z["behavior"]["raw_winner"]["mean"],
    )
    print(
        "ZERO kappa deterministic Q=",
        z["deterministic"]["q_min"]["mean"],
        "raw=",
        z["deterministic"]["raw_winner"]["mean"],
        "dBeh=",
        z["deterministic"]["action_behavior_l1"],
        "OOD=",
        z["deterministic"]["classifier_ood_fraction"],
    )
    print(
        "ZERO kappa stochastic Q=",
        z["stochastic"]["q_min"]["mean"],
        "raw=",
        z["stochastic"]["raw_winner"]["mean"],
        "dBeh=",
        z["stochastic"]["action_behavior_l1"],
        "OOD=",
        z["stochastic"]["classifier_ood_fraction"],
    )
    print(
        "ZERO lambda=",
        x["zero_lambda"]["mean"],
    )

    print(
        "POS kappa behavior residual=",
        p["behavior"]["residual"]["mean"],
        "Q=",
        p["behavior"]["q_min"]["mean"],
    )
    print(
        "POS kappa deterministic residual=",
        p["deterministic"]["residual"]["mean"],
    )
    print(
        "POS lambda=",
        x["positive_lambda"]["mean"],
    )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-AA AUDIT COMPLETE")


if __name__ == "__main__":
    main()
