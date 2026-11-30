#!/usr/bin/env python3
"""
CCAC-HVAC V3-V: scale-consistent OOD-weight audit.

Official CCAC uses:
    Bellman MSE + [-lambda * (Qc_ood - kappa)]
with cost_scale=1.

Our HVAC adaptation uses s=1/288 for cost, kappa, and Qc. Under
Q'=sQ, y'=sy, k'=sk:
    Bellman MSE -> s^2
    linear OOD term -> s
so leaving the OOD coefficient at 1 changes relative strength by 1/s=288.

To preserve objective geometry up to a common s^2 factor, multiply the
OOD term by s.

Branches:
1) weight=1 control
2) weight=1/288 scale-consistent treatment
3) weight=0 Bellman-only sentinel

Both dual networks are frozen in every branch to isolate this coefficient.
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
import run_ccac_v3u_cost_drift_source_audit as v3u

ROOT = Path(__file__).resolve().parents[1]
V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"
V3O_PATH = Path(__file__).resolve().parent / "run_ccac_v3o_ongoing_bc_actor_pilot.py"
V3U_PATH = Path(__file__).resolve().parent / "run_ccac_v3u_cost_drift_source_audit.py"

OUT = ROOT / "results/ccac_v3v_scale_consistent_ood_weight_v1"
REPORT = OUT / "audit_report.json"
LOG = OUT / "audit_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"

EXPECTED_V3M_SHA256 = "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
EXPECTED_V3O_SHA256 = "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
EXPECTED_V3U_SHA256 = "57825564c2742dfe62eebd82a535f707d398e09965b049356cea63ea1de80e13"

SEED = 0
BATCH = 512
STEPS = 500
AUDIT_N = 4096
LOG_STEPS = {0,1,5,10,25,50,75,100,150,200,300,400,500}
BC_STEPS = 2000
ALPHA = 1.0
COST_CRITIC_LR = 1e-4
S = 1.0 / 288.0

BRANCHES = (
    ("ood_weight_1_control", 1.0),
    ("ood_weight_1over288_scale_consistent", S),
    ("ood_weight_0_bellman_sentinel", 0.0),
)

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def make_weighted_cost_update(ood_weight: float):
    def update(
        self, observations, next_observations, actions, costs,
        cost_thresholds, next_cost_thresholds, done
    ):
        sc = torch.cat([observations, cost_thresholds[:, None]], dim=1)
        next_sc = torch.cat([next_observations, next_cost_thresholds[:, None]], dim=1)
        _, qc_list = self.cost_critic.predict(sc, actions)

        with torch.no_grad():
            next_action, _ = self._actor_forward(next_sc, False, True)
            qc_targ, _ = self.cost_critic_old.predict(next_sc, next_action)
            backup = v3m.cost_bellman_backup(costs, qc_targ, done, self.gamma_c)

            noise = torch.randn(
                observations.shape[0], self.cvae.latent_dim, device=self.device
            ).clamp_(-1.0, 1.0)
            generated_sa = self.cvae.decode(
                sc, cost_thresholds[:, None], noise
            )
            generated_sac = torch.cat(
                [generated_sa, cost_thresholds[:, None]], dim=1
            )
            mask = (
                self.classifier.predict(generated_sac, self.ood_threshold) == 1
            )

        bellman = self.cost_critic.loss(backup, qc_list).mean()
        ood_fraction = float(mask.float().mean().item())
        ood_unweighted = torch.zeros((), dtype=bellman.dtype, device=bellman.device)
        ood_q_mean = None
        ood_kappa_mean = None
        ood_resid_mean = None
        lambda_mean = None

        if int(mask.sum().item()) > 0:
            ood_sa = generated_sa[mask]
            ood_cost = cost_thresholds[mask]
            ood_s = ood_sa[:, :self.state_dim]
            ood_a = ood_sa[:, self.state_dim:]
            ood_sc = torch.cat([ood_s, ood_cost[:, None]], dim=1)
            qc_ood, _ = self.cost_critic.predict(ood_sc, ood_a)

            with torch.no_grad():
                lambda_fixed = self.qc_lag(
                    ood_cost[:, None]
                ).squeeze().clamp(-20.0, self.max_lag).exp()

            ood_unweighted = (
                -lambda_fixed * (qc_ood - ood_cost)
            ).mean()

            ood_q_mean = float(qc_ood.detach().mean().item())
            ood_kappa_mean = float(ood_cost.mean().item())
            ood_resid_mean = float(
                (qc_ood.detach() - ood_cost).mean().item()
            )
            lambda_mean = float(lambda_fixed.mean().item())

        weighted_ood = ood_weight * ood_unweighted
        total = bellman + weighted_ood

        self.cost_critic_optim.zero_grad()
        total.backward()
        self.cost_critic_optim.step()

        return total, {
            "loss/cost_critic_loss": float(total.detach().item()),
            "loss/bellman_only": float(bellman.detach().item()),
            "loss/ood_unweighted": float(ood_unweighted.detach().item()),
            "loss/ood_weighted": float(weighted_ood.detach().item()),
            "loss/qc": float(qc_targ.mean().item()),
            "loss/ood_fraction": ood_fraction,
            "diag/ood_q_mean": ood_q_mean,
            "diag/ood_kappa_mean": ood_kappa_mean,
            "diag/ood_q_minus_kappa_mean": ood_resid_mean,
            "diag/qc_lambda_fixed_mean": lambda_mean,
        }
    return update

def main():
    print("=" * 88)
    print("CCAC-HVAC V3-V SCALE-CONSISTENT OOD-WEIGHT AUDIT")
    print("=" * 88)

    for path, expected, label in (
        (V3M_PATH, EXPECTED_V3M_SHA256, "V3-M"),
        (V3O_PATH, EXPECTED_V3O_SHA256, "V3-O"),
        (V3U_PATH, EXPECTED_V3U_SHA256, "V3-U"),
    ):
        if not path.exists() or sha256(path) != expected:
            raise SystemExit(
                f"Pinned {label} kernel missing or SHA256 mismatch: {path}"
            )

    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {OUT}")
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
    reward = torch.as_tensor(ds.rewards * v3m.REWARD_SCALE, dtype=torch.float32)
    cost = torch.as_tensor(ds.costs * v3m.COST_SCALE, dtype=torch.float32)
    kappa = torch.as_tensor(ds.cost_thresholds * v3m.COST_SCALE, dtype=torch.float32)
    next_kappa = torch.as_tensor(
        ds.next_cost_thresholds * v3m.COST_SCALE, dtype=torch.float32
    )
    done = torch.as_tensor(ds.done, dtype=torch.float32)

    next_behavior_action = torch.roll(act, shifts=-1, dims=0).clone()
    next_behavior_action[done > 0.5] = 0.0

    audit_idx = torch.arange(min(AUDIT_N, ds.n_transitions), dtype=torch.long)
    audit_obs = obs[audit_idx]
    audit_next_obs = next_obs[audit_idx]
    audit_act = act[audit_idx]
    audit_cost = cost[audit_idx]
    audit_kappa = kappa[audit_idx]
    audit_next_kappa = next_kappa[audit_idx]
    audit_done = done[audit_idx]
    audit_next_behavior_action = next_behavior_action[audit_idx]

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
        warm, obs, act, kappa, audit_obs, audit_act, audit_kappa
    )

    v3o.BC_LOG = old_bc_log
    v3o.BC_STEPS = old_bc_steps
    v3o.BC_LOG_STEPS = old_bc_log_steps

    warm_state = copy.deepcopy(warm.state_dict())

    report = {
        "version": "ccac_v3v_scale_consistent_ood_weight_v1",
        "scientific_role": "unit-consistent OOD coefficient audit",
        "v3m_kernel_sha256": sha256(V3M_PATH),
        "v3o_kernel_sha256": sha256(V3O_PATH),
        "v3u_kernel_sha256": sha256(V3U_PATH),
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "seed": SEED,
        "steps": STEPS,
        "cost_scale_s": S,
        "derived_scale_consistent_ood_weight": S,
        "alpha": ALPHA,
        "cost_critic_lr": COST_CRITIC_LR,
        "dual_state": "both frozen",
        "branches": {},
        "shared_bc_warmstart_records": bc_records,
    }

    if LOG.exists():
        LOG.unlink()

    started = time.time()

    for branch_name, ood_weight in BRANCHES:
        print("\n" + "-" * 88)
        print(f"BRANCH: {branch_name} ood_weight={ood_weight:.12g}")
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
            model.actor.parameters(), lr=v3m.ACTOR_LR
        )
        model.cost_critic_optim = torch.optim.Adam(
            model.cost_critic.parameters(), lr=COST_CRITIC_LR
        )
        model.critic_optim = torch.optim.Adam(
            model.critic.parameters(), lr=v3m.REWARD_CRITIC_LR
        )

        for p in model.qc_lag.parameters():
            p.requires_grad_(False)
        for p in model.actor_lag.parameters():
            p.requires_grad_(True)
        model.lagrangian_optim = torch.optim.Adam(
            model.actor_lag.parameters(), lr=0.0
        )

        model.cost_critic_loss_cvae = MethodType(
            make_weighted_cost_update(ood_weight), model
        )
        v3o.TD3BC_ALPHA = ALPHA
        model.actor_loss = MethodType(
            v3o.make_normalized_bc_actor_update(), model
        )

        v3m.set_rng_state(base_rng)
        model.train()
        v3m.refreeze_generator(model)
        model.qc_lag.eval()

        batch_rng = np.random.RandomState(SEED + 101)
        trajectory = []
        stop = None

        initial = {
            "branch": branch_name,
            "ood_weight": ood_weight,
            "step": 0,
            **v3o.support_audit(model, audit_obs, audit_act, audit_kappa),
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

        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(initial, sort_keys=True) + "\n")

        print(
            f"{0:4d} Qbeh={initial['cost_behavior_mean']:.4g} "
            f"Qpi-k={initial['cost_policy_minus_kappa_mean']:+.4g}"
        )

        for step in range(1, STEPS + 1):
            ids = torch.as_tensor(
                batch_rng.choice(
                    ds.n_transitions, size=BATCH, replace=True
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
                    "ood_weight": ood_weight,
                    "step": step,
                    "reward_q_target_mean": float(reward_stats["loss/qr"]),
                    "reward_critic_loss": float(
                        reward_stats["loss/critic_loss"]
                    ),
                    "cost_q_target_mean": float(cost_stats["loss/qc"]),
                    "cost_critic_loss": float(
                        cost_stats["loss/cost_critic_loss"]
                    ),
                    "bellman_loss_only": float(
                        cost_stats["loss/bellman_only"]
                    ),
                    "ood_unweighted": float(
                        cost_stats["loss/ood_unweighted"]
                    ),
                    "ood_weighted": float(
                        cost_stats["loss/ood_weighted"]
                    ),
                    "ood_q_mean": cost_stats["diag/ood_q_mean"],
                    "ood_q_minus_kappa_mean": cost_stats[
                        "diag/ood_q_minus_kappa_mean"
                    ],
                    **actor_stats,
                    **v3o.support_audit(
                        model, audit_obs, audit_act, audit_kappa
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
                with LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, sort_keys=True) + "\n")

                print(
                    f"{step:4d} "
                    f"Qtarget={rec['cost_q_target_mean']:.4g} "
                    f"Qbeh={rec['cost_behavior_mean']:.4g} "
                    f"Qood={rec['ood_q_mean']:.4g} "
                    f"Qpi-k={rec['cost_policy_minus_kappa_mean']:+.4g} "
                    f"BkPi-k={rec['audit/policy_backup_minus_kappa_mean']:+.4g} "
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
                ]

                if not all(math.isfinite(float(x)) for x in required):
                    stop = {"step": step, "reason": "non-finite diagnostic"}
                elif (
                    rec["cost_behavior_mean"] > 5.0
                    or rec["cost_policy_mean"] > 5.0
                ):
                    stop = {"step": step, "reason": "cost inflation guard"}
                elif (
                    rec["actor_mean_abs"] > 0.95
                    or rec["actor_frac_abs_gt_0p99"] > 0.90
                ):
                    stop = {"step": step, "reason": "actor saturation guard"}

                if stop is not None:
                    print("STOP:", stop)
                    break

        report["branches"][branch_name] = {
            "ood_weight": ood_weight,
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
    print("V3-V SUMMARY")
    print("=" * 88)

    for branch_name, ood_weight in BRANCHES:
        b = report["branches"][branch_name]
        x = b["last"]
        print(
            branch_name,
            "ood_weight=",
            ood_weight,
            "completed=",
            b["completed_steps"],
            "stop=",
            b["stop"],
        )
        print(
            "  Qtarget=", x.get("cost_q_target_mean"),
            "Qbeh=", x["cost_behavior_mean"],
            "Qpi=", x["cost_policy_mean"],
            "Qood=", x.get("ood_q_mean"),
            "Qpi-k=", x["cost_policy_minus_kappa_mean"],
        )
        print(
            "  policyBackup-k=",
            x["audit/policy_backup_minus_kappa_mean"],
            "behaviorBackup-k=",
            x["audit/behavior_backup_minus_kappa_mean"],
            "OODpi=",
            x["policy_classifier_ood_fraction"],
            "dBeh=",
            x["policy_behavior_mean_abs_diff"],
        )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("BC LOG:", BC_LOG)
    print("BC LOG SHA256:", sha256(BC_LOG))
    print("V3-V AUDIT COMPLETE")


if __name__ == "__main__":
    main()
