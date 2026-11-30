#!/usr/bin/env python3
"""
CCAC-HVAC V3-N: behavior-cloned actor initialization pilot.

Uses the V3-M implementation as the pinned training kernel.

Research question
-----------------
V3-G showed that the randomly initialized deterministic actor is already
~96% OOD before RL updates. V3-M then showed that, after stabilizing the
cost critic with lr=1e-4, reward and safety actor gradients eventually
become strongly aligned while the actor saturates.

V3-N isolates actor INITIALIZATION only:

1) random_actor_control
   - exact V3-M treatment setup
   - cost critic lr = 1e-4
   - no BC warm-start

2) bc_warmstart_2000
   - same starting model
   - 2000 actor-only deterministic behavior-cloning updates
   - then discard BC optimizer state
   - copy actor weights to actor_old
   - create a fresh actor Adam optimizer
   - run the exact same RL actor/cost/reward updates as control

No BC term is used during RL. If the warm-start branch returns to the
boundary, initialization alone is insufficient and an ongoing support
regularizer is justified.

This is a short mechanism pilot, not final training.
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


ROOT = Path(__file__).resolve().parents[1]
V3M_PATH = Path(__file__).resolve().parent / "run_ccac_v3m_cost_lr_actor_pilot.py"

OUT = ROOT / "results/ccac_v3n_bc_warmstart_actor_pilot_v1"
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

BRANCHES = (
    ("random_actor_control", False),
    ("bc_warmstart_2000", True),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def support_audit(model, obs, behavior_action, kappa):
    base = v3m.audit_model(
        model,
        obs,
        behavior_action,
        kappa,
    )

    sc = torch.cat(
        [obs, kappa[:, None]],
        dim=1,
    )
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


def behavior_clone_warmstart(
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

    initial = {
        "bc_step": 0,
        "bc_loss": None,
        **support_audit(
            model,
            audit_obs,
            audit_act,
            audit_kappa,
        ),
    }
    records.append(initial)

    with BC_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(initial, sort_keys=True) + "\n")

    print(
        "  BC",
        f"{0:4d}",
        f"|a|={initial['actor_mean_abs']:.4f}",
        f"Δbeh={initial['policy_behavior_mean_abs_diff']:.4f}",
        f"OODπ={initial['policy_classifier_ood_fraction']:.3f}",
    )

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
            [
                obs_all[ids],
                kappa_all[ids, None],
            ],
            dim=1,
        )

        deterministic_action, _ = model.actor(
            sc,
            deterministic=True,
            with_logprob=False,
        )

        loss = torch.mean(
            (
                deterministic_action
                - act_all[ids]
            )
            ** 2
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step in BC_LOG_STEPS:
            rec = {
                "bc_step": step,
                "bc_loss": float(
                    loss.detach().item()
                ),
                **support_audit(
                    model,
                    audit_obs,
                    audit_act,
                    audit_kappa,
                ),
            }
            records.append(rec)

            with BC_LOG.open(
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
                "  BC",
                f"{step:4d}",
                f"loss={rec['bc_loss']:.5g}",
                f"|a|={rec['actor_mean_abs']:.4f}",
                f"Δbeh={rec['policy_behavior_mean_abs_diff']:.4f}",
                f"OODπ={rec['policy_classifier_ood_fraction']:.3f}",
            )

    return records


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-N BC-WARMSTART ACTOR PILOT")
    print("=" * 88)

    if not V3M_PATH.exists():
        raise SystemExit(
            "Required V3-M kernel missing: "
            f"{V3M_PATH}"
        )
    if sha256(V3M_PATH) != EXPECTED_V3M_SHA256:
        raise SystemExit(
            "V3-M kernel SHA256 mismatch; "
            "refusing to run against an unpinned implementation."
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
        max(
            1,
            min(
                torch.get_num_threads(),
                8,
            ),
        )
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

    base = v3m.build_model(ds)
    v3m.load_frozen_generator(base)
    base.setup_optimizers(
        actor_lr=v3m.ACTOR_LR,
        critic_lr=v3m.REWARD_CRITIC_LR,
        vae_lr=v3m.VAE_LR,
    )
    base.train()
    v3m.refreeze_generator(base)

    base_state = copy.deepcopy(
        base.state_dict()
    )
    shared_opt_state = v3m.optimizer_state(
        base
    )
    base_rng = v3m.get_rng_state()

    audit_idx = torch.arange(
        min(
            AUDIT_N,
            ds.n_transitions,
        ),
        dtype=torch.long,
    )
    audit_obs = obs[audit_idx]
    audit_act = act[audit_idx]
    audit_kappa = kappa[audit_idx]

    report = {
        "version": "ccac_v3n_bc_warmstart_actor_pilot_v1",
        "scientific_role": "paired short actor-initialization mechanism pilot",
        "v3m_kernel_sha256": sha256(V3M_PATH),
        "dataset_sha256": sha256(v3m.DATA),
        "protocol_sha256": sha256(v3m.PROTOCOL),
        "generator_sha256": sha256(v3m.GEN),
        "seed": SEED,
        "rl_steps": RL_STEPS,
        "bc_steps": BC_STEPS,
        "bc_lr": BC_LR,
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
        "bc_used_during_rl": False,
        "generator_classifier_frozen": True,
        "branches": {},
    }

    if LOG.exists():
        LOG.unlink()
    if BC_LOG.exists():
        BC_LOG.unlink()

    started = time.time()

    for branch_name, use_bc_warmstart in BRANCHES:
        print("\n" + "-" * 88)
        print(
            f"BRANCH: {branch_name} "
            f"bc_warmstart={use_bc_warmstart}"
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
            base_state,
            strict=True,
        )
        v3m.restore_shared_optimizer_state(
            model,
            shared_opt_state,
        )

        model.train()
        v3m.refreeze_generator(model)

        # Optional actor-only BC initialization.
        v3m.set_rng_state(base_rng)

        bc_records = []
        if use_bc_warmstart:
            bc_records = behavior_clone_warmstart(
                model,
                obs,
                act,
                kappa,
                audit_obs,
                audit_act,
                audit_kappa,
            )

            # Make target actor coherent with the new initialized actor.
            model.actor_old.load_state_dict(
                model.actor.state_dict(),
                strict=True,
            )

        # Fresh actor optimizer in BOTH branches so the treatment differs
        # only in actor weights, not optimizer momentum/state.
        model.actor_optim = torch.optim.Adam(
            model.actor.parameters(),
            lr=v3m.ACTOR_LR,
        )

        # V3-L selected cost-critic optimizer scale.
        model.cost_critic_optim = torch.optim.Adam(
            model.cost_critic.parameters(),
            lr=COST_CRITIC_LR,
        )

        model.cost_critic_loss_cvae = MethodType(
            v3m.make_reference_min_cost_update(),
            model,
        )
        model.actor_loss = MethodType(
            v3m.make_actor_update(),
            model,
        )

        # Reset RL randomness so both branches see the same stochastic
        # action/noise sequence conditional on their actor weights.
        v3m.set_rng_state(base_rng)

        model.train()
        v3m.refreeze_generator(model)

        batch_rng = np.random.RandomState(
            SEED + 101
        )

        trajectory = []
        stop = None

        initial = {
            "branch": branch_name,
            "bc_warmstart": use_bc_warmstart,
            "step": 0,
            **support_audit(
                model,
                audit_obs,
                audit_act,
                audit_kappa,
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
            f"|a|={initial['actor_mean_abs']:.4f} "
            f"sat={initial['actor_frac_abs_gt_0p99']:.3f} "
            f"Δbeh={initial['policy_behavior_mean_abs_diff']:.4f} "
            f"OODπ={initial['policy_classifier_ood_fraction']:.3f} "
            f"Qpi={initial['cost_policy_mean']:.4g} "
            f"Qpi-k={initial['cost_policy_minus_kappa_mean']:+.4g}"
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

            _, actor_stats = model.actor_loss(
                obs[ids],
                kappa[ids],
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
                    "bc_warmstart": use_bc_warmstart,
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
                    "ood_min_winner_fraction": cost_stats[
                        "diag/ood_min_winner_fraction"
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

                print(
                    f"{step:4d} "
                    f"|a|={rec['actor_mean_abs']:.4f} "
                    f"sat={rec['actor_frac_abs_gt_0p99']:.3f} "
                    f"Δbeh={rec['policy_behavior_mean_abs_diff']:.4f} "
                    f"OODπ={rec['policy_classifier_ood_fraction']:.3f} "
                    f"Qpi={rec['cost_policy_mean']:.4g} "
                    f"Qpi-k={rec['cost_policy_minus_kappa_mean']:+.4g} "
                    f"cos={rec['diag/actor_reward_safety_grad_cosine']} "
                    f"gS/gR={rec['diag/actor_safety_to_reward_grad_ratio']}"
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
                    rec["actor_mean_abs"]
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

                elif (
                    rec["cost_q_target_mean"]
                    < 1e-12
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
            "bc_warmstart": use_bc_warmstart,
            "bc_records": bc_records,
            "completed_steps": (
                trajectory[-1]["step"]
                if trajectory
                else 0
            ),
            "stop": stop,
            "trajectory": trajectory,
            "last": (
                trajectory[-1]
                if trajectory
                else None
            ),
        }

    report["elapsed_seconds"] = (
        time.time() - started
    )

    control = report["branches"][
        "random_actor_control"
    ]
    treatment = report["branches"][
        "bc_warmstart_2000"
    ]

    if (
        control["stop"] is not None
        and treatment["stop"] is None
    ):
        verdict = (
            "BC_WARMSTART_QUALIFIED_STABILITY_PASS"
        )
    elif (
        control["stop"] is not None
        and treatment["stop"] is not None
    ):
        verdict = "BOTH_UNSTABLE"
    elif (
        control["stop"] is None
        and treatment["stop"] is not None
    ):
        verdict = (
            "BC_WARMSTART_REJECTED_CONTROL_STABLER"
        )
    else:
        verdict = (
            "BOTH_SURVIVED_REQUIRES_METRIC_COMPARISON"
        )

    report["paired_verdict"] = verdict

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
    print("V3-N SUMMARY")
    print("=" * 88)
    print("PAIRED VERDICT:", verdict)

    for branch_name, _ in BRANCHES:
        branch = report["branches"][
            branch_name
        ]
        last = branch["last"]

        print(
            branch_name,
            "completed=",
            branch["completed_steps"],
            "stop=",
            branch["stop"],
        )

        if last:
            print(
                "  |a|=",
                last["actor_mean_abs"],
                "sat=",
                last["actor_frac_abs_gt_0p99"],
                "Δbeh=",
                last[
                    "policy_behavior_mean_abs_diff"
                ],
                "OODπ=",
                last[
                    "policy_classifier_ood_fraction"
                ],
            )
            print(
                "  Qpi=",
                last["cost_policy_mean"],
                "Qpi-k=",
                last[
                    "cost_policy_minus_kappa_mean"
                ],
            )

            if last["step"] > 0:
                print(
                    "  gradient cosine=",
                    last[
                        "diag/actor_reward_safety_grad_cosine"
                    ],
                    "safety/reward=",
                    last[
                        "diag/actor_safety_to_reward_grad_ratio"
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
    if BC_LOG.exists():
        print("BC LOG:", BC_LOG)
        print(
            "BC LOG SHA256:",
            sha256(BC_LOG),
        )
    print("V3-N PILOT COMPLETE")


if __name__ == "__main__":
    main()
