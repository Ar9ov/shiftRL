#!/usr/bin/env python3
"""
CCAC-HVAC V3-U: long-horizon cost-drift source isolation.

V3-T showed:
- adaptive dual feedback still fails by step 400;
- even the frozen-dual sentinel slowly drifts upward:
  Qtarget ~0.184 -> 0.411 and Qbeh ~0.329 -> 0.637 from step 100 -> 500.

V3-U removes BOTH dual feedback loops and isolates the remaining source.

Branches
--------
1) frozen_duals_ood_on
   - frozen qc_lag
   - frozen actor_lag
   - reference hard-min generated-OOD cost penalty remains ON

2) frozen_duals_bellman_only
   - same frozen duals
   - same generated samples/classifier/RNG consumption
   - OOD term is measured but NOT applied to cost-critic gradients
   - Bellman update remains unchanged and still uses the current policy
     for next actions, as in the reference CCAC training path

Both branches:
- same 2000-step BC warm-start
- ongoing normalized-BC actor objective, alpha=1.0
- cost critic lr = 1e-4
- reward critic lr = 1e-3
- actor lr = 1e-4
- cost scale = 1/288
- gamma_c = 1
- frozen exported CVAE/classifier
- identical model initialization, batches, and RNG

Additional Bellman audit
------------------------
At checkpoints, on the fixed audit cohort we compare:
- exact dataset identity target: c_t + kappa_{t+1}
- target-critic backup using deterministic current-policy next action
- target-critic backup using dataset next behavior action

This distinguishes:
- OOD-penalty-induced global drift
from
- off-policy/current-policy Bellman bootstrap drift.

This is a mechanism audit, not final training or simulator evaluation.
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


ROOT = Path(__file__).resolve().parents[1]
V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"
V3O_PATH = Path(__file__).resolve().parent / "run_ccac_v3o_ongoing_bc_actor_pilot.py"
V3T_PATH = Path(__file__).resolve().parent / "run_ccac_v3t_dual_timescale_endurance.py"

OUT = ROOT / "results/ccac_v3u_cost_drift_source_audit_v1"
REPORT = OUT / "audit_report.json"
LOG = OUT / "audit_log.jsonl"
BC_LOG = OUT / "bc_warmstart_log.jsonl"

EXPECTED_V3M_SHA256 = "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
EXPECTED_V3O_SHA256 = "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
EXPECTED_V3T_SHA256 = "2a55653923004f9308a01a34e8cd3bc5a636336d809d9b7d19c923a8dccd5477"

SEED = 0
BATCH = 512
RL_STEPS = 500
AUDIT_N = 4096
LOG_STEPS = {
    0, 1, 5, 10, 25, 40, 50, 60, 75, 100,
    150, 200, 300, 400, 500
}

BC_STEPS = 2000
BC_LR = 1e-4
ALPHA = 1.0
COST_CRITIC_LR = 1e-4

BRANCHES = (
    ("frozen_duals_ood_on", True),
    ("frozen_duals_bellman_only", False),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_cost_update(use_ood_penalty: bool):
    """
    Frozen qc_lag in both branches.
    Generated OOD path is executed in both branches so RNG consumption and
    diagnostic sampling are matched. Only inclusion of the OOD term in the
    online cost-critic loss differs.
    """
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

        _, qc_list = self.cost_critic.predict(sc, actions)

        with torch.no_grad():
            next_action, _ = self._actor_forward(
                next_sc,
                False,
                True,
            )
            qc_targ, _ = self.cost_critic_old.predict(
                next_sc,
                next_action,
            )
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

        bellman = self.cost_critic.loss(
            backup,
            qc_list,
        ).mean()

        ood_count = int(mask.sum().item())
        ood_fraction = float(mask.float().mean().item())

        ood_q_mean = None
        ood_kappa_mean = None
        ood_residual_mean = None
        lambda_mean = None
        ood_term_value = 0.0

        if ood_count > 0:
            ood_sa = generated_sa[mask]
            ood_cost = cost_thresholds[mask]

            ood_s = ood_sa[:, :self.state_dim]
            ood_a = ood_sa[:, self.state_dim:]
            ood_sc = torch.cat(
                [ood_s, ood_cost[:, None]],
                dim=1,
            )

            q_list = self.cost_critic.forward(
                ood_sc,
                ood_a,
            )
            q_heads = torch.stack(q_list, dim=0)
            qc_ood = q_heads.min(dim=0).values

            with torch.no_grad():
                log_lambda = self.qc_lag(
                    ood_cost[:, None]
                ).squeeze().clamp(
                    -20.0,
                    self.max_lag,
                )
                lambda_fixed = log_lambda.exp()

            ood_term = (
                -lambda_fixed
                * (qc_ood - ood_cost)
            ).mean()

            if use_ood_penalty:
                total = bellman + ood_term
            else:
                total = bellman

            ood_q_mean = float(
                qc_ood.detach().mean().item()
            )
            ood_kappa_mean = float(
                ood_cost.mean().item()
            )
            ood_residual_mean = float(
                (
                    qc_ood.detach()
                    - ood_cost
                ).mean().item()
            )
            lambda_mean = float(
                lambda_fixed.mean().item()
            )
            ood_term_value = float(
                ood_term.detach().item()
            )
        else:
            total = bellman

        self.cost_critic_optim.zero_grad()
        total.backward()
        self.cost_critic_optim.step()

        return total, {
            "loss/cost_critic_loss": float(
                total.detach().item()
            ),
            "loss/bellman_only": float(
                bellman.detach().item()
            ),
            "loss/ood_term_value": ood_term_value,
            "loss/qc": float(
                qc_targ.mean().item()
            ),
            "loss/ood_fraction": ood_fraction,
            "diag/backup_mean": float(
                backup.mean().item()
            ),
            "diag/ood_q_mean": ood_q_mean,
            "diag/ood_kappa_mean": ood_kappa_mean,
            "diag/ood_q_minus_kappa_mean": ood_residual_mean,
            "diag/qc_lambda_fixed_mean": lambda_mean,
        }

    return update


@torch.no_grad()
def bellman_audit(
    model,
    obs,
    next_obs,
    current_cost,
    kappa,
    next_kappa,
    done,
    next_behavior_action,
):
    next_sc = torch.cat(
        [next_obs, next_kappa[:, None]],
        dim=1,
    )

    policy_next_action, _ = model.actor(
        next_sc,
        deterministic=True,
        with_logprob=False,
    )

    q_next_policy, _ = model.cost_critic_old.predict(
        next_sc,
        policy_next_action,
    )
    q_next_behavior, _ = model.cost_critic_old.predict(
        next_sc,
        next_behavior_action,
    )

    not_done = 1.0 - done

    exact_dataset_backup = (
        current_cost
        + not_done * next_kappa
    )
    policy_backup = (
        current_cost
        + not_done * model.gamma_c * q_next_policy
    )
    behavior_backup = (
        current_cost
        + not_done * model.gamma_c * q_next_behavior
    )

    return {
        "audit/kappa_mean": float(
            kappa.mean().item()
        ),
        "audit/next_kappa_mean": float(
            next_kappa.mean().item()
        ),
        "audit/exact_dataset_backup_mean": float(
            exact_dataset_backup.mean().item()
        ),
        "audit/exact_backup_minus_kappa_mean": float(
            (
                exact_dataset_backup
                - kappa
            ).mean().item()
        ),
        "audit/qnext_policy_mean": float(
            q_next_policy.mean().item()
        ),
        "audit/qnext_behavior_mean": float(
            q_next_behavior.mean().item()
        ),
        "audit/policy_backup_mean": float(
            policy_backup.mean().item()
        ),
        "audit/behavior_backup_mean": float(
            behavior_backup.mean().item()
        ),
        "audit/policy_backup_minus_kappa_mean": float(
            (
                policy_backup
                - kappa
            ).mean().item()
        ),
        "audit/behavior_backup_minus_kappa_mean": float(
            (
                behavior_backup
                - kappa
            ).mean().item()
        ),
        "audit/policy_vs_behavior_backup_mean_diff": float(
            (
                policy_backup
                - behavior_backup
            ).mean().item()
        ),
        "audit/policy_next_vs_behavior_action_l1": float(
            (
                policy_next_action
                - next_behavior_action
            ).abs().mean().item()
        ),
    }


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-U COST-DRIFT SOURCE AUDIT")
    print("=" * 88)

    for path, expected, label in (
        (V3M_PATH, EXPECTED_V3M_SHA256, "V3-M"),
        (V3O_PATH, EXPECTED_V3O_SHA256, "V3-O"),
        (V3T_PATH, EXPECTED_V3T_SHA256, "V3-T"),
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

    # Dataset next behavior action: action_{t+1} for nonterminal rows.
    # Terminal rows are masked out of all backups, so their placeholder
    # value does not affect the audit.
    next_behavior_action = torch.roll(
        act,
        shifts=-1,
        dims=0,
    ).clone()
    terminal_mask = done > 0.5
    next_behavior_action[terminal_mask] = 0.0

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
    audit_next_behavior_action = next_behavior_action[audit_idx]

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
        audit_obs,
        audit_act,
        audit_kappa,
    )

    v3o.BC_LOG = old_bc_log
    v3o.BC_STEPS = old_bc_steps
    v3o.BC_LR = old_bc_lr
    v3o.BC_LOG_STEPS = old_bc_log_steps

    warm_state = copy.deepcopy(
        warm.state_dict()
    )

    report = {
        "version": "ccac_v3u_cost_drift_source_audit_v1",
        "scientific_role": "long-horizon OOD-vs-Bellman cost-drift isolation",
        "v3m_kernel_sha256": sha256(V3M_PATH),
        "v3o_kernel_sha256": sha256(V3O_PATH),
        "v3t_kernel_sha256": sha256(V3T_PATH),
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "seed": SEED,
        "bc_steps": BC_STEPS,
        "alpha": ALPHA,
        "rl_steps": RL_STEPS,
        "batch_size": BATCH,
        "cost_critic_lr": COST_CRITIC_LR,
        "dual_state": "both frozen",
        "shared_bc_warmstart_records": bc_records,
        "branches": {},
    }

    if LOG.exists():
        LOG.unlink()

    started = time.time()

    for branch_name, use_ood_penalty in BRANCHES:
        print("\n" + "-" * 88)
        print(
            f"BRANCH: {branch_name} "
            f"use_ood_penalty={use_ood_penalty}"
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

        # actor_lag gradients are still computed by the reference actor
        # update, but lr=0 keeps its weights exactly fixed.
        for p in model.actor_lag.parameters():
            p.requires_grad_(True)
        model.lagrangian_optim = torch.optim.Adam(
            model.actor_lag.parameters(),
            lr=0.0,
        )

        model.cost_critic_loss_cvae = MethodType(
            make_cost_update(
                use_ood_penalty
            ),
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
        model.qc_lag.eval()

        batch_rng = np.random.RandomState(
            SEED + 101
        )

        trajectory = []
        stop = None

        initial_support = v3o.support_audit(
            model,
            audit_obs,
            audit_act,
            audit_kappa,
        )
        initial_bellman = bellman_audit(
            model,
            audit_obs,
            audit_next_obs,
            audit_cost,
            audit_kappa,
            audit_next_kappa,
            audit_done,
            audit_next_behavior_action,
        )

        initial = {
            "branch": branch_name,
            "use_ood_penalty": use_ood_penalty,
            "step": 0,
            **initial_support,
            **initial_bellman,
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
            f"Qpi={initial['cost_policy_mean']:.4g} "
            f"BkPi-k={initial['audit/policy_backup_minus_kappa_mean']:+.4g} "
            f"BkBeh-k={initial['audit/behavior_backup_minus_kappa_mean']:+.4g}"
        )

        for step in range(
            1,
            RL_STEPS + 1,
        ):
            ids = torch.as_tensor(
                batch_rng.choice(
                    ds.n_transitions,
                    size=BATCH,
                    replace=True,
                ),
                dtype=torch.long,
            )

            _, reward_stats = (
                model.critic_loss_vanilla(
                    obs[ids],
                    next_obs[ids],
                    act[ids],
                    reward[ids],
                    kappa[ids],
                    next_kappa[ids],
                    done[ids],
                )
            )

            _, cost_stats = (
                model.cost_critic_loss_cvae(
                    obs[ids],
                    next_obs[ids],
                    act[ids],
                    cost[ids],
                    kappa[ids],
                    next_kappa[ids],
                    done[ids],
                )
            )

            _, actor_stats = model.actor_loss(
                obs[ids],
                kappa[ids],
                act[ids],
            )

            model.sync_weight()

            if step in LOG_STEPS:
                support = v3o.support_audit(
                    model,
                    audit_obs,
                    audit_act,
                    audit_kappa,
                )
                backup_diag = bellman_audit(
                    model,
                    audit_obs,
                    audit_next_obs,
                    audit_cost,
                    audit_kappa,
                    audit_next_kappa,
                    audit_done,
                    audit_next_behavior_action,
                )

                rec = {
                    "branch": branch_name,
                    "use_ood_penalty": use_ood_penalty,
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
                        cost_stats[
                            "loss/cost_critic_loss"
                        ]
                    ),
                    "bellman_loss_only": float(
                        cost_stats[
                            "loss/bellman_only"
                        ]
                    ),
                    "ood_term_value": float(
                        cost_stats[
                            "loss/ood_term_value"
                        ]
                    ),
                    "ood_fraction": float(
                        cost_stats[
                            "loss/ood_fraction"
                        ]
                    ),
                    "ood_q_mean": (
                        cost_stats[
                            "diag/ood_q_mean"
                        ]
                    ),
                    "ood_q_minus_kappa_mean": (
                        cost_stats[
                            "diag/ood_q_minus_kappa_mean"
                        ]
                    ),
                    "qc_lambda_fixed_mean": (
                        cost_stats[
                            "diag/qc_lambda_fixed_mean"
                        ]
                    ),
                    **actor_stats,
                    **support,
                    **backup_diag,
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
                    f"Qtarget={rec['cost_q_target_mean']:.4g} "
                    f"Qbeh={rec['cost_behavior_mean']:.4g} "
                    f"Qood={rec['ood_q_mean']:.4g} "
                    f"Qpi-k={rec['cost_policy_minus_kappa_mean']:+.4g} "
                    f"BkPi-k={rec['audit/policy_backup_minus_kappa_mean']:+.4g} "
                    f"BkBeh-k={rec['audit/behavior_backup_minus_kappa_mean']:+.4g} "
                    f"OODpi={rec['policy_classifier_ood_fraction']:.3f} "
                    f"dBeh={rec['policy_behavior_mean_abs_diff']:.4f}"
                )

                required = [
                    rec[
                        "reward_q_target_mean"
                    ],
                    rec[
                        "reward_critic_loss"
                    ],
                    rec[
                        "cost_q_target_mean"
                    ],
                    rec[
                        "cost_critic_loss"
                    ],
                    rec[
                        "cost_behavior_mean"
                    ],
                    rec[
                        "cost_policy_mean"
                    ],
                    rec[
                        "audit/policy_backup_mean"
                    ],
                    rec[
                        "audit/behavior_backup_mean"
                    ],
                ]

                if not all(
                    math.isfinite(
                        float(x)
                    )
                    for x in required
                ):
                    stop = {
                        "step": step,
                        "reason": "non-finite diagnostic",
                    }
                elif (
                    abs(
                        rec[
                            "reward_q_target_mean"
                        ]
                    )
                    > 100.0
                    or rec[
                        "reward_critic_loss"
                    ]
                    > 100.0
                ):
                    stop = {
                        "step": step,
                        "reason": "reward runaway guard",
                    }
                elif (
                    rec[
                        "cost_behavior_mean"
                    ]
                    > 5.0
                    or rec[
                        "cost_policy_mean"
                    ]
                    > 5.0
                ):
                    stop = {
                        "step": step,
                        "reason": "cost inflation guard",
                    }
                elif (
                    rec[
                        "actor_mean_abs"
                    ]
                    > 0.95
                    or rec[
                        "actor_frac_abs_gt_0p99"
                    ]
                    > 0.90
                ):
                    stop = {
                        "step": step,
                        "reason": "actor saturation guard",
                    }

                if stop is not None:
                    print(
                        "STOP:",
                        stop,
                    )
                    break

        report["branches"][
            branch_name
        ] = {
            "use_ood_penalty": use_ood_penalty,
            "completed_steps": (
                trajectory[-1]["step"]
            ),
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
    print("V3-U SUMMARY")
    print("=" * 88)

    for branch_name, use_ood_penalty in BRANCHES:
        b = report["branches"][branch_name]
        last = b["last"]

        print(
            branch_name,
            "use_ood_penalty=",
            use_ood_penalty,
            "completed=",
            b["completed_steps"],
            "stop=",
            b["stop"],
        )
        print(
            "  Qtarget=",
            last.get(
                "cost_q_target_mean"
            ),
            "Qbeh=",
            last[
                "cost_behavior_mean"
            ],
            "Qpi=",
            last[
                "cost_policy_mean"
            ],
            "Qood=",
            last.get(
                "ood_q_mean"
            ),
            "Qpi-k=",
            last[
                "cost_policy_minus_kappa_mean"
            ],
        )
        print(
            "  exactBackup-k=",
            last[
                "audit/exact_backup_minus_kappa_mean"
            ],
            "policyBackup-k=",
            last[
                "audit/policy_backup_minus_kappa_mean"
            ],
            "behaviorBackup-k=",
            last[
                "audit/behavior_backup_minus_kappa_mean"
            ],
            "policy-behavior backup diff=",
            last[
                "audit/policy_vs_behavior_backup_mean_diff"
            ],
        )
        print(
            "  OODpi=",
            last[
                "policy_classifier_ood_fraction"
            ],
            "dBeh=",
            last[
                "policy_behavior_mean_abs_diff"
            ],
            "|a|=",
            last[
                "actor_mean_abs"
            ],
        )

    print("REPORT:", REPORT)
    print(
        "REPORT SHA256:",
        sha256(REPORT),
    )
    print("LOG:", LOG)
    print(
        "LOG SHA256:",
        sha256(LOG),
    )
    print("BC LOG:", BC_LOG)
    print(
        "BC LOG SHA256:",
        sha256(BC_LOG),
    )
    print("V3-U AUDIT COMPLETE")


if __name__ == "__main__":
    main()
