#!/usr/bin/env python3
"""
CCAC-HVAC V3-AB: zero-budget Bellman-anchor audit.

Purpose
-------
V3-AA showed that, at kappa=0, behavior, deterministic-policy, and
stochastic-policy actions all receive nearly identical Qc (~0.1), despite
very different classifier OOD status.

Before changing Softplus, distinguish:
1) failure to fit an exact zero target, versus
2) a positive bootstrap offset on nonterminal zero-cost transitions.

For kappa=0:
- cost_t = 0 exactly
- next_kappa = 0 exactly
- terminal Bellman target is exactly 0
- nonterminal Bellman target is target_Q(next_state, next_action)

This audit reproduces the corrected V3-Y treatment for 100 updates and
measures separately:
- all zero-kappa terminal rows
- a fixed random zero-kappa nonterminal cohort
- a fixed positive-kappa cohort

For zero nonterminal rows it compares target-Q/backups using:
- stochastic current-policy next actions (training path)
- deterministic current-policy next actions
- dataset next behavior actions

It also records current online behavior-Q and raw pre-Softplus logits.

Interpretation
--------------
A) zero-terminal Q -> near 0, zero-nonterminal Q remains positive:
   positive offset is primarily bootstrap propagation / target anchoring.

B) zero-terminal Q also remains materially > 0:
   even direct zero-target rows are not being fit; parameterization/objective
   pressure is implicated more directly.

C) stochastic/deterministic/behavior next target Q are nearly identical:
   actor stochasticity is not the source of the bootstrap offset.

D) stochastic next target Q is materially larger:
   training-time stochastic continuation contributes to the offset.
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
V3AA_PATH = Path(__file__).resolve().parent / "run_ccac_v3aa_zero_budget_critic_audit.py"

OUT = ROOT / "results/ccac_v3ab_zero_budget_bellman_anchor_v1"
REPORT = OUT / "audit_report.json"
LOG = OUT / "audit_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"

EXPECTED_V3M_SHA256 = "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
EXPECTED_V3O_SHA256 = "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
EXPECTED_V3V_SHA256 = "97d2806f4157a0d90ae4428becbaacd732696d7b05f6bb3bc80633341b425ad9"
EXPECTED_V3Y_SHA256 = "a13e2d5d5c11c2243ceb296df645b66abe2697c695ce90411f70849c1a7af486"
EXPECTED_V3AA_SHA256 = "7a0b030e82cad922b6ec1e217fd220f1c08fb66c915ba97120b0e893942a5ced"

SEED = 0
BATCH = 512
STEPS = 100
LOG_STEPS = {0, 1, 5, 10, 25, 50, 75, 100}

BC_STEPS = 2000
S = 1.0 / 288.0
SOURCE_RESIDUAL_SCALE = 1.0 / S
OOD_WEIGHT = S
COST_CRITIC_LR = 1e-4
ACTOR_LAG_LR = 1e-4

ZERO_NONTERM_N = 2048
POS_N = 2048
MC_DRAWS = 8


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
def raw_min_q(critic, sc, action):
    data = torch.cat([sc, action], dim=-1)
    raw_heads = torch.stack(
        [torch.squeeze(net(data), -1) for net in critic.q_nets],
        dim=0,
    )
    q_heads = F.softplus(raw_heads)
    q_min, winner = q_heads.min(dim=0)
    raw_winner = raw_heads.gather(
        0, winner.unsqueeze(0)
    ).squeeze(0)
    return q_min, raw_winner


@torch.no_grad()
def current_behavior_q(model, obs, action, kappa):
    sc = torch.cat([obs, kappa[:, None]], dim=1)
    q, raw = raw_min_q(
        model.cost_critic,
        sc,
        action,
    )
    return {
        "q": stats(q),
        "raw": stats(raw),
        "q_le_1e-6_fraction": float(
            (q <= 1e-6).float().mean().item()
        ),
        "q_le_1e-4_fraction": float(
            (q <= 1e-4).float().mean().item()
        ),
        "q_le_1e-3_fraction": float(
            (q <= 1e-3).float().mean().item()
        ),
    }


@torch.no_grad()
def next_backup_modes(
    model,
    next_obs,
    cost,
    next_kappa,
    done,
    next_behavior_action,
    mc_draws=MC_DRAWS,
):
    next_sc = torch.cat(
        [next_obs, next_kappa[:, None]],
        dim=1,
    )

    det_action, _ = model._actor_forward(
        next_sc, True, False
    )
    q_det, raw_det = raw_min_q(
        model.cost_critic_old,
        next_sc,
        det_action,
    )

    q_beh, raw_beh = raw_min_q(
        model.cost_critic_old,
        next_sc,
        next_behavior_action,
    )

    q_stoch_all = []
    raw_stoch_all = []
    for _ in range(mc_draws):
        a, _ = model._actor_forward(
            next_sc, False, False
        )
        q, raw = raw_min_q(
            model.cost_critic_old,
            next_sc,
            a,
        )
        q_stoch_all.append(q)
        raw_stoch_all.append(raw)

    q_stoch = torch.stack(q_stoch_all, dim=0)
    raw_stoch = torch.stack(raw_stoch_all, dim=0)

    not_done = 1.0 - done

    backup_det = (
        cost
        + not_done * model.gamma_c * q_det
    )
    backup_beh = (
        cost
        + not_done * model.gamma_c * q_beh
    )
    backup_stoch = (
        cost[None, :]
        + not_done[None, :]
        * model.gamma_c
        * q_stoch
    )

    return {
        "det_target_q": stats(q_det),
        "det_target_raw": stats(raw_det),
        "det_backup": stats(backup_det),

        "behavior_target_q": stats(q_beh),
        "behavior_target_raw": stats(raw_beh),
        "behavior_backup": stats(backup_beh),

        "stoch_target_q": stats(q_stoch),
        "stoch_target_raw": stats(raw_stoch),
        "stoch_backup": stats(backup_stoch),

        "stoch_minus_det_target_mean": float(
            q_stoch.mean().item()
            - q_det.mean().item()
        ),
        "stoch_minus_behavior_target_mean": float(
            q_stoch.mean().item()
            - q_beh.mean().item()
        ),
        "det_minus_behavior_target_mean": float(
            q_det.mean().item()
            - q_beh.mean().item()
        ),
    }


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-AB ZERO-BUDGET BELLMAN-ANCHOR AUDIT")
    print("=" * 88)

    for path, expected, label in (
        (V3M_PATH, EXPECTED_V3M_SHA256, "V3-M"),
        (V3O_PATH, EXPECTED_V3O_SHA256, "V3-O"),
        (V3V_PATH, EXPECTED_V3V_SHA256, "V3-V"),
        (V3Y_PATH, EXPECTED_V3Y_SHA256, "V3-Y"),
        (V3AA_PATH, EXPECTED_V3AA_SHA256, "V3-AA"),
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

    # Dataset action at t+1. Terminal placeholder is irrelevant because
    # terminal backup is multiplied by (1-done)=0.
    next_behavior_action = torch.roll(
        act, shifts=-1, dims=0
    ).clone()
    next_behavior_action[done > 0.5] = 0.0

    zero_terminal_all = torch.where(
        (kappa == 0) & (done > 0.5)
    )[0].cpu().numpy()

    zero_nonterminal_all = torch.where(
        (kappa == 0) & (done <= 0.5)
    )[0].cpu().numpy()

    positive_all = torch.where(
        kappa > 0
    )[0].cpu().numpy()

    cohort_rng = np.random.RandomState(20261103)

    zt_idx = torch.as_tensor(
        zero_terminal_all,
        dtype=torch.long,
    )

    znt_idx = torch.as_tensor(
        cohort_rng.choice(
            zero_nonterminal_all,
            size=min(
                ZERO_NONTERM_N,
                len(zero_nonterminal_all),
            ),
            replace=False,
        ),
        dtype=torch.long,
    )

    pos_idx = torch.as_tensor(
        cohort_rng.choice(
            positive_all,
            size=min(POS_N, len(positive_all)),
            replace=False,
        ),
        dtype=torch.long,
    )

    # Balanced cohort only for BC warm-start logging.
    bc_idx = torch.cat(
        [
            znt_idx[:1024],
            pos_idx[:1024],
        ],
        dim=0,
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
        obs[bc_idx],
        act[bc_idx],
        kappa[bc_idx],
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
        warm_state, strict=True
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

    def cohort_block(idx):
        return {
            "n": int(idx.shape[0]),
            "current_behavior": current_behavior_q(
                model,
                obs[idx],
                act[idx],
                kappa[idx],
            ),
            "next_backup": next_backup_modes(
                model,
                next_obs[idx],
                cost[idx],
                next_kappa[idx],
                done[idx],
                next_behavior_action[idx],
                MC_DRAWS,
            ),
            "cost_mean": float(
                cost[idx].mean().item()
            ),
            "kappa_mean": float(
                kappa[idx].mean().item()
            ),
            "next_kappa_mean": float(
                next_kappa[idx].mean().item()
            ),
            "done_fraction": float(
                done[idx].mean().item()
            ),
        }

    def record(step):
        train_rng = v3m.get_rng_state()

        torch.manual_seed(
            700000 + step
        )

        rec = {
            "step": step,
            "zero_terminal": cohort_block(
                zt_idx
            ),
            "zero_nonterminal": cohort_block(
                znt_idx
            ),
            "positive": cohort_block(
                pos_idx
            ),
        }

        v3m.set_rng_state(
            train_rng
        )

        trajectory.append(rec)

        with LOG.open(
            "a", encoding="utf-8"
        ) as f:
            f.write(
                json.dumps(
                    rec, sort_keys=True
                )
                + "\n"
            )

        zt = rec["zero_terminal"]
        zn = rec["zero_nonterminal"]

        print(
            f"{step:4d} "
            f"ZT Qbeh={zt['current_behavior']['q']['mean']:.6g} "
            f"raw={zt['current_behavior']['raw']['mean']:.4g} "
            f"backup={zt['next_backup']['stoch_backup']['mean']:.6g} "
            f"| "
            f"ZNT Qbeh={zn['current_behavior']['q']['mean']:.6g} "
            f"raw={zn['current_behavior']['raw']['mean']:.4g} "
            f"Bstoch={zn['next_backup']['stoch_backup']['mean']:.6g} "
            f"Bdet={zn['next_backup']['det_backup']['mean']:.6g} "
            f"Bbeh={zn['next_backup']['behavior_backup']['mean']:.6g}"
        )

        print(
            f"     ZNT target differences: "
            f"stoch-det={zn['next_backup']['stoch_minus_det_target_mean']:+.6g} "
            f"stoch-beh={zn['next_backup']['stoch_minus_behavior_target_mean']:+.6g} "
            f"det-beh={zn['next_backup']['det_minus_behavior_target_mean']:+.6g}"
        )

    if LOG.exists():
        LOG.unlink()

    print("\n" + "-" * 88)
    print("SINGLE BRANCH: corrected V3-Y treatment")
    print("-" * 88)

    record(0)

    started = time.time()

    for step in range(
        1, STEPS + 1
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
        "version": "ccac_v3ab_zero_budget_bellman_anchor_v1",
        "scientific_role": "terminal-vs-nonterminal zero-budget Bellman anchor audit",
        "v3m_kernel_sha256": sha256(V3M_PATH),
        "v3o_kernel_sha256": sha256(V3O_PATH),
        "v3v_kernel_sha256": sha256(V3V_PATH),
        "v3y_kernel_sha256": sha256(V3Y_PATH),
        "v3aa_kernel_sha256": sha256(V3AA_PATH),
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "seed": SEED,
        "steps": STEPS,
        "mc_draws": MC_DRAWS,
        "zero_terminal_n": int(
            zt_idx.shape[0]
        ),
        "zero_nonterminal_n": int(
            znt_idx.shape[0]
        ),
        "positive_n": int(
            pos_idx.shape[0]
        ),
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
    print("V3-AB SUMMARY")
    print("=" * 88)

    x = trajectory[-1]
    zt = x["zero_terminal"]
    zn = x["zero_nonterminal"]

    print(
        "ZERO TERMINAL:",
        "Qbeh=",
        zt["current_behavior"]["q"]["mean"],
        "raw=",
        zt["current_behavior"]["raw"]["mean"],
        "backup=",
        zt["next_backup"]["stoch_backup"]["mean"],
    )

    print(
        "ZERO NONTERMINAL:",
        "Qbeh=",
        zn["current_behavior"]["q"]["mean"],
        "raw=",
        zn["current_behavior"]["raw"]["mean"],
        "stoch backup=",
        zn["next_backup"]["stoch_backup"]["mean"],
        "det backup=",
        zn["next_backup"]["det_backup"]["mean"],
        "behavior backup=",
        zn["next_backup"]["behavior_backup"]["mean"],
    )

    print(
        "ZNT target diffs:",
        "stoch-det=",
        zn["next_backup"]["stoch_minus_det_target_mean"],
        "stoch-beh=",
        zn["next_backup"]["stoch_minus_behavior_target_mean"],
        "det-beh=",
        zn["next_backup"]["det_minus_behavior_target_mean"],
    )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-AB AUDIT COMPLETE")


if __name__ == "__main__":
    main()
