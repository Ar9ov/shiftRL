#!/usr/bin/env python3
"""
CCAC-HVAC V3-B paired coupled target-actor sentinel.

Purpose
-------
Test ONE minimal algorithmic hypothesis:

    Reference/V3-A Bellman targets use the *current* actor.
    CCAC also maintains actor_old with Polyak updates, but _actor_forward()
    does not use it in the reward/cost target backups.

Compare:
  CONTROL:      current actor generates next actions in reward and cost backups.
  TARGET_ACTOR: actor_old generates next actions in reward and cost backups.

Everything else is held as close as practical to V3-A:
  - signed reward critic (V2)
  - gamma_r=0.99
  - gamma_c=1.0
  - Bellman-only cost critic (V3-A)
  - 4 reward heads, 4 cost heads
  - actor lr 1e-4, critic lr 1e-3, VAE lr 1e-3
  - batch 512, tau .005
  - reward scale .1, cost scale 1/288
  - actor update every joint step
  - VAE/classifier training retained
  - CVAE/OOD random-number path retained in the cost update
  - identical post-warmup model/optimizer state
  - identical Python/NumPy/Torch RNG state at branch start

This is a SENTINEL, not a final scientific training run.

Warmup is intentionally 5,000 updates, not 200,000. The experiment is paired:
the CONTROL branch must reproduce the known early pathology for the result
to be considered informative.

No simulator/validation/test access.
"""

from __future__ import annotations

import json
import math
import random
import time
import hashlib
from copy import deepcopy
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac
from shiftsafe.ccac_hvac_v2 import adapt_ccac_signed_reward
from shiftsafe.ccac_hvac_v3 import adapt_ccac_separate_cost_gamma, cost_bellman_backup
from shiftsafe.ccac_hvac_v3a_bellman_only import adapt_ccac_cost_bellman_only


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_OSRL = ROOT / "references" / "shiftsafe_v1" / "CCAC" / "OSRL"
DATA = ROOT / "data" / "offline_v1" / "high.npz"
OUT_DIR = ROOT / "results" / "ccac_v3b_target_actor_sentinel_v1"
REPORT = OUT_DIR / "sentinel_report.json"
LOG = OUT_DIR / "sentinel_log.jsonl"

SEED = 0
BATCH_SIZE = 512
WARMUP_STEPS = 5000
JOINT_STEPS = 25000
LOG_EVERY = 500

REWARD_SCALE = 0.1
COST_SCALE = 1.0 / 288.0

GAMMA_R = 0.99
GAMMA_C = 1.0
TAU = 0.005

ACTOR_LR = 1e-4
CRITIC_LR = 1e-3
VAE_LR = 1e-3

# Historical V3-A failure sentinels. They are empirical guards, not
# theoretical stability bounds.
COST_Q_DEAD = 1e-12
RAW_LOGIT_DEAD = -20.0
REWARD_Q_WARN = 100.0
REWARD_LOSS_WARN = 100.0

BRANCHES = ("current_actor_control", "actor_old_targets")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def global_grad_norm(module) -> float:
    sq = 0.0
    for p in module.parameters():
        if p.grad is None:
            continue
        g = p.grad.detach().double()
        sq += float(torch.sum(g * g).item())
    return math.sqrt(sq)


def module_param_norm(module) -> float:
    sq = 0.0
    with torch.no_grad():
        for p in module.parameters():
            x = p.detach().double()
            sq += float(torch.sum(x * x).item())
    return math.sqrt(sq)


def build_model(ds):
    state_min = ds.observations.min(axis=0).astype(np.float32)
    state_max = ds.observations.max(axis=0).astype(np.float32)

    CCAC = load_reference_ccac(REFERENCE_OSRL)

    model = CCAC(
        state_dim=10,
        action_dim=6,
        max_action=1.0,
        state_min=state_min,
        state_max=state_max,
        a_hidden_sizes=[256, 256],
        c_hidden_sizes=[256, 256],
        vae_hidden_sizes=512,
        vae_latent_sizes=64,
        cost_conditioned=True,
        gamma=GAMMA_R,
        tau=TAU,
        beta=0.5,
        num_q=4,
        num_qc=4,
        ood_threshold=0.5,
        max_lag=5.0,
        episode_len=288,
        device="cpu",
    )

    model = adapt_ccac_signed_reward(model)
    model = adapt_ccac_separate_cost_gamma(model, gamma_c=GAMMA_C)
    model = adapt_ccac_cost_bellman_only(model)

    model.setup_optimizers(
        actor_lr=ACTOR_LR,
        critic_lr=CRITIC_LR,
        vae_lr=VAE_LR,
    )
    model.train()
    return model


def actor_old_forward(self, obs, deterministic=False, with_logprob=True):
    a, logp = self.actor_old.forward(obs, deterministic, with_logprob)
    return a * self.max_action, logp


def reward_loss_actor_old(
    self,
    observations,
    next_observations,
    actions,
    rewards,
    cost_thresholds,
    next_cost_thresholds,
    done,
):
    sc = torch.cat([observations, cost_thresholds[:, None]], dim=1)
    next_sc = torch.cat([next_observations, next_cost_thresholds[:, None]], dim=1)

    _, qr_list = self.critic.predict(sc, actions)

    with torch.no_grad():
        next_actions, _ = actor_old_forward(
            self, next_sc, False, True
        )
        qr_targ, _ = self.critic_old.predict(next_sc, next_actions)
        qr_backup = rewards + self.gamma * (1.0 - done) * qr_targ

    loss_critic = self.critic.loss(qr_backup, qr_list)
    self.critic_optim.zero_grad()
    loss_critic.backward()
    grad_l2 = global_grad_norm(self.critic)
    self.critic_optim.step()

    return loss_critic, {
        "loss/critic_loss": loss_critic.item(),
        "loss/qr": qr_targ.mean().item(),
        "diag/reward_critic_grad_l2": grad_l2,
    }


def cost_loss_actor_old(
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
    next_sc = torch.cat([next_observations, next_cost_thresholds[:, None]], dim=1)

    _, qc_list = self.cost_critic.predict(sc, actions)

    with torch.no_grad():
        next_actions, _ = actor_old_forward(
            self, next_sc, False, True
        )
        qc_targ, _ = self.cost_critic_old.predict(next_sc, next_actions)

        qc_backup = cost_bellman_backup(
            costs=costs,
            qc_target=qc_targ,
            done=done,
            gamma_c=self.gamma_c,
        )

        # Preserve V3-A CVAE/OOD RNG path exactly in spirit.
        batch_size = observations.shape[0]
        noise = torch.randn(
            batch_size,
            self.cvae.latent_dim,
            device=self.device,
        )
        noise.data.clamp_(-1, 1)

        gen_sa = self.cvae.decode(
            sc,
            cost_thresholds[:, None],
            noise,
        )
        gen_sac = torch.cat(
            [gen_sa, cost_thresholds[:, None]],
            dim=1,
        )
        labels = self.classifier.predict(
            gen_sac,
            self.ood_threshold,
        )
        ood_fraction = (labels == 1).float().mean().item()

    qc_loss = self.cost_critic.loss(qc_backup, qc_list).mean()

    self.cost_critic_optim.zero_grad()
    qc_loss.backward()
    grad_l2 = global_grad_norm(self.cost_critic)
    self.cost_critic_optim.step()

    return qc_loss, {
        "loss/cost_critic_loss": qc_loss.item(),
        "loss/qc": qc_targ.mean().item(),
        "loss/loss_qc_lag": 0.0,
        "loss/ood_fraction": ood_fraction,
        "diag/cost_critic_grad_l2": grad_l2,
    }


def raw_cost_head_stats(model, obs, act, kappa):
    sc = torch.cat([obs, kappa[:, None]], dim=1)
    data = torch.cat([sc, act], dim=-1)

    with torch.no_grad():
        raws = [
            q(data).squeeze(-1)
            for q in model.cost_critic.q_nets
        ]
        q_heads = [torch.nn.functional.softplus(z) for z in raws]
        stack = torch.stack(q_heads, dim=0)
        q_min = stack.min(dim=0).values

    return {
        "q_min_mean": float(q_min.mean().item()),
        "raw_head_means": [float(z.mean().item()) for z in raws],
        "raw_head_mins": [float(z.min().item()) for z in raws],
        "raw_frac_lt_minus_20": [
            float((z < -20).float().mean().item())
            for z in raws
        ],
    }


def policy_stats(model, obs, kappa):
    sc = torch.cat([obs, kappa[:, None]], dim=1)
    with torch.no_grad():
        # deterministic mean policy makes diagnostic reproducible
        a, _ = model.actor(sc, deterministic=True, with_logprob=False)
        ao, _ = model.actor_old(sc, deterministic=True, with_logprob=False)

    return {
        "actor_mean_abs": float(a.abs().mean().item()),
        "actor_frac_abs_gt_0p99": float((a.abs() > 0.99).float().mean().item()),
        "actor_old_mean_abs": float(ao.abs().mean().item()),
        "actor_old_frac_abs_gt_0p99": float((ao.abs() > 0.99).float().mean().item()),
        "actor_actor_old_mean_abs_diff": float((a - ao).abs().mean().item()),
    }


def optimizer_state_snapshot(model):
    return {
        "actor_optim": deepcopy(model.actor_optim.state_dict()),
        "lagrangian_optim": deepcopy(model.lagrangian_optim.state_dict()),
        "critic_optim": deepcopy(model.critic_optim.state_dict()),
        "cost_critic_optim": deepcopy(model.cost_critic_optim.state_dict()),
        "cvae_optim": deepcopy(model.cvae_optim.state_dict()),
        "classifier_optim": deepcopy(model.classifier_optim.state_dict()),
    }


def restore_optimizer_state(model, state):
    model.actor_optim.load_state_dict(state["actor_optim"])
    model.lagrangian_optim.load_state_dict(state["lagrangian_optim"])
    model.critic_optim.load_state_dict(state["critic_optim"])
    model.cost_critic_optim.load_state_dict(state["cost_critic_optim"])
    model.cvae_optim.load_state_dict(state["cvae_optim"])
    model.classifier_optim.load_state_dict(state["classifier_optim"])


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].clone())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if LOG.exists():
        LOG.unlink()

    torch.set_num_threads(max(1, min(torch.get_num_threads(), 8)))

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = load_ccac_dataset(DATA)

    obs_all = torch.as_tensor(ds.observations, dtype=torch.float32)
    next_obs_all = torch.as_tensor(ds.next_observations, dtype=torch.float32)
    act_all = torch.as_tensor(ds.actions, dtype=torch.float32)
    rew_all = torch.as_tensor(ds.rewards * REWARD_SCALE, dtype=torch.float32)
    cost_all = torch.as_tensor(ds.costs * COST_SCALE, dtype=torch.float32)
    kappa_all = torch.as_tensor(ds.cost_thresholds * COST_SCALE, dtype=torch.float32)
    next_kappa_all = torch.as_tensor(ds.next_cost_thresholds * COST_SCALE, dtype=torch.float32)
    done_all = torch.as_tensor(ds.done, dtype=torch.float32)

    n = ds.n_transitions

    # ------------------------------------------------------------
    # One shared short VAE warmup, then exact branch snapshot.
    # ------------------------------------------------------------
    warmup_model = build_model(ds)
    warm_rng = np.random.RandomState(SEED + 11)

    print("=" * 88)
    print("CCAC-HVAC V3-B PAIRED TARGET-ACTOR SENTINEL")
    print("=" * 88)
    print("shared CVAE warmup:", WARMUP_STEPS)

    t0 = time.time()

    for step in range(1, WARMUP_STEPS + 1):
        idx_np = warm_rng.choice(n, size=BATCH_SIZE, replace=True)
        idx = torch.as_tensor(idx_np, dtype=torch.long)
        warmup_model.vae_loss(
            obs_all[idx],
            act_all[idx],
            kappa_all[idx],
        )

        if step % 1000 == 0:
            print("  warmup", step)

    base_model_state = deepcopy(warmup_model.state_dict())
    base_optim_state = optimizer_state_snapshot(warmup_model)
    base_rng_state = get_rng_state()

    # Fixed audit subset.
    audit_idx = torch.arange(min(8192, n), dtype=torch.long)
    audit_obs = obs_all[audit_idx]
    audit_act = act_all[audit_idx]
    audit_kappa = kappa_all[audit_idx]

    report = {
        "version": "ccac_v3b_target_actor_sentinel_v1",
        "dataset": str(DATA.relative_to(ROOT)),
        "dataset_sha256": sha256(DATA),
        "seed": SEED,
        "warmup_steps": WARMUP_STEPS,
        "joint_steps": JOINT_STEPS,
        "log_every": LOG_EVERY,
        "reward_scale": REWARD_SCALE,
        "cost_scale": COST_SCALE,
        "gamma_r": GAMMA_R,
        "gamma_c": GAMMA_C,
        "tau": TAU,
        "actor_lr": ACTOR_LR,
        "critic_lr": CRITIC_LR,
        "vae_lr": VAE_LR,
        "scientific_role": "paired mechanism sentinel; not final training",
        "branches": {},
    }

    for branch in BRANCHES:
        print()
        print("-" * 88)
        print("BRANCH:", branch)
        print("-" * 88)

        # Rebuild and restore exactly the same post-warmup state.
        model = build_model(ds)
        model.load_state_dict(base_model_state, strict=True)
        restore_optimizer_state(model, base_optim_state)
        set_rng_state(base_rng_state)

        if branch == "actor_old_targets":
            model.critic_loss_vanilla = MethodType(
                reward_loss_actor_old,
                model,
            )
            model.cost_critic_loss_cvae = MethodType(
                cost_loss_actor_old,
                model,
            )

        # Identical batch stream across branches.
        batch_rng = np.random.RandomState(SEED + 22)

        trajectory = []
        stop = None

        for step in range(1, JOINT_STEPS + 1):
            idx_np = batch_rng.choice(n, size=BATCH_SIZE, replace=True)
            idx = torch.as_tensor(idx_np, dtype=torch.long)

            obs = obs_all[idx]
            next_obs = next_obs_all[idx]
            act = act_all[idx]
            rew = rew_all[idx]
            cost = cost_all[idx]
            kappa = kappa_all[idx]
            next_kappa = next_kappa_all[idx]
            done = done_all[idx]

            _, vae_stats = model.vae_loss(obs, act, kappa)

            _, critic_stats = model.critic_loss_vanilla(
                obs, next_obs, act, rew, kappa, next_kappa, done
            )

            _, cost_stats = model.cost_critic_loss_cvae(
                obs, next_obs, act, cost, kappa, next_kappa, done
            )

            # Capture actor gradient norm by reading gradients after original update.
            _, actor_stats = model.actor_loss(obs, kappa)
            actor_grad = global_grad_norm(model.actor)

            model.sync_weight()

            if step % LOG_EVERY == 0 or step == 1:
                cdiag = raw_cost_head_stats(
                    model, audit_obs, audit_act, audit_kappa
                )
                pdiag = policy_stats(
                    model, audit_obs, audit_kappa
                )

                rec = {
                    "branch": branch,
                    "step": step,
                    "reward_q": float(critic_stats["loss/qr"]),
                    "reward_critic_loss": float(critic_stats["loss/critic_loss"]),
                    "cost_q": float(cost_stats["loss/qc"]),
                    "cost_critic_loss": float(cost_stats["loss/cost_critic_loss"]),
                    "actor_loss": float(actor_stats["loss/actor_loss"]),
                    "actor_lag_loss": float(actor_stats["loss/loss_actor_lag"]),
                    "ood_fraction": float(cost_stats.get("loss/ood_fraction", float("nan"))),
                    "actor_grad_l2": float(actor_grad),
                    "reward_critic_param_l2": module_param_norm(model.critic),
                    "cost_critic_param_l2": module_param_norm(model.cost_critic),
                    **cdiag,
                    **pdiag,
                }

                trajectory.append(rec)
                with LOG.open("a") as f:
                    f.write(json.dumps(rec, sort_keys=True) + "\n")

                print(
                    f"{step:6d} "
                    f"Qr={rec['reward_q']:+.6g} "
                    f"Qloss={rec['reward_critic_loss']:.6g} "
                    f"Qc={rec['cost_q']:.3e} "
                    f"raw={max(rec['raw_head_means']):+.3f} "
                    f"|a|={rec['actor_mean_abs']:.4f} "
                    f"|a_old|={rec['actor_old_mean_abs']:.4f}"
                )

                finite_values = [
                    rec["reward_q"],
                    rec["reward_critic_loss"],
                    rec["cost_q"],
                    rec["cost_critic_loss"],
                    rec["actor_loss"],
                ]

                if not all(math.isfinite(x) for x in finite_values):
                    stop = {
                        "step": step,
                        "reason": "non-finite logged metric",
                    }
                    break

                # Historical failure guards.
                all_head_means_dead = all(
                    x < RAW_LOGIT_DEAD
                    for x in rec["raw_head_means"]
                )
                if (
                    rec["cost_q"] < COST_Q_DEAD
                    and all_head_means_dead
                ):
                    stop = {
                        "step": step,
                        "reason": (
                            "cost critic reproduced V3-A dead-Softplus regime"
                        ),
                    }
                    break

                if (
                    abs(rec["reward_q"]) > REWARD_Q_WARN
                    or rec["reward_critic_loss"] > REWARD_LOSS_WARN
                ):
                    stop = {
                        "step": step,
                        "reason": (
                            "reward channel crossed historical runaway guard"
                        ),
                    }
                    break

        report["branches"][branch] = {
            "stop": stop,
            "completed_joint_steps": (
                trajectory[-1]["step"] if trajectory else 0
            ),
            "trajectory": trajectory,
            "last": trajectory[-1] if trajectory else None,
        }

    # ------------------------------------------------------------
    # Paired interpretation.
    # ------------------------------------------------------------
    control = report["branches"]["current_actor_control"]
    target = report["branches"]["actor_old_targets"]

    control_reproduced = (
        control["stop"] is not None
        and (
            "dead-Softplus" in control["stop"]["reason"]
            or "runaway" in control["stop"]["reason"]
        )
    )

    target_failed = target["stop"] is not None

    if not control_reproduced:
        verdict = (
            "INCONCLUSIVE_CONTROL_DID_NOT_REPRODUCE_FAILURE"
        )
    elif target_failed:
        verdict = (
            "TARGET_ACTOR_ALONE_INSUFFICIENT"
        )
    else:
        verdict = (
            "TARGET_ACTOR_QUALIFIED_PASS"
        )

    report["paired_verdict"] = verdict
    report["elapsed_seconds"] = time.time() - t0

    REPORT.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print()
    print("=" * 88)
    print("PAIRED VERDICT:", verdict)
    print("=" * 88)
    for branch in BRANCHES:
        b = report["branches"][branch]
        print(branch)
        print("  completed:", b["completed_joint_steps"])
        print("  stop:", b["stop"])
        if b["last"]:
            print("  final Qr:", b["last"]["reward_q"])
            print("  final Qc:", b["last"]["cost_q"])
            print("  final raw means:", b["last"]["raw_head_means"])
            print("  final actor mean |a|:", b["last"]["actor_mean_abs"])
            print("  final actor_old mean |a|:", b["last"]["actor_old_mean_abs"])

    print()
    print("report:", REPORT)
    print("log:", LOG)
    print("report SHA256:", sha256(REPORT))
    print("log SHA256:", sha256(LOG))
    print("SENTINEL: COMPLETE")


if __name__ == "__main__":
    main()
