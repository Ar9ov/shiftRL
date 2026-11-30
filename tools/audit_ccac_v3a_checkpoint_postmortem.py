from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac
from shiftsafe.ccac_hvac_v2 import adapt_ccac_signed_reward
from shiftsafe.ccac_hvac_v3 import adapt_ccac_separate_cost_gamma, cost_bellman_backup
from shiftsafe.ccac_hvac_v3a_bellman_only import adapt_ccac_cost_bellman_only


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_OSRL = ROOT / "references" / "shiftsafe_v1" / "CCAC" / "OSRL"
DATASET = ROOT / "data" / "offline_v1" / "high.npz"
CHECKPOINT = ROOT / "results" / "ccac_hvac_v3a" / "high_seed0" / "final_model.pt"
LOG_PATH = ROOT / "results" / "ccac_hvac_v3a" / "high_seed0" / "training_log.jsonl"
OUT = ROOT / "results" / "ccac_hvac_v3a" / "high_seed0" / "checkpoint_postmortem_v1.json"

SEED = 20261102
AUDIT_N = 16384
BUDGET_N = 8192
GRAD_N = 2048
CHUNK = 2048
REWARD_SCALE = 0.1
COST_SCALE = 1.0 / 288.0
GAMMA_R = 0.99
GAMMA_C = 1.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stats_np(x) -> dict:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    finite = np.isfinite(a)
    if not finite.all():
        return {
            "n": int(a.size),
            "finite_fraction": float(finite.mean()),
        }
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "p01": float(np.quantile(a, 0.01)),
        "p05": float(np.quantile(a, 0.05)),
        "p25": float(np.quantile(a, 0.25)),
        "median": float(np.quantile(a, 0.50)),
        "p75": float(np.quantile(a, 0.75)),
        "p95": float(np.quantile(a, 0.95)),
        "p99": float(np.quantile(a, 0.99)),
        "max": float(a.max()),
        "finite_fraction": 1.0,
    }


def safe_corr(a, b) -> float | None:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size != b.size or a.size < 2:
        return None
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    if float(a.std()) == 0.0 or float(b.std()) == 0.0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def fit_stats(pred, target) -> dict:
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    return {
        "mse": float(np.mean((p - y) ** 2)),
        "mae": float(np.mean(np.abs(p - y))),
        "corr": safe_corr(p, y),
        "prediction": stats_np(p),
        "target": stats_np(y),
    }


def discounted_rtg(values, episode_ids, gamma: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    episode_ids = np.asarray(episode_ids).reshape(-1)
    out = np.zeros_like(values, dtype=np.float64)
    for ep in np.unique(episode_ids):
        idx = np.flatnonzero(episode_ids == ep)
        g = 0.0
        for i in idx[::-1]:
            g = float(values[i]) + float(gamma) * g
            out[i] = g
    return out


def grad_norm(parameters) -> dict:
    total_sq = 0.0
    max_abs = 0.0
    n_with_grad = 0
    finite = True
    for p in parameters:
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        n_with_grad += 1
        finite = finite and bool(torch.isfinite(g).all())
        total_sq += float(torch.sum(g * g))
        max_abs = max(max_abs, float(g.abs().max()))
    return {
        "l2": float(math.sqrt(total_sq)),
        "absmax": float(max_abs),
        "tensors_with_grad": int(n_with_grad),
        "finite": bool(finite),
    }


def param_group_stats(state: dict, prefix: str) -> dict:
    vals = []
    for k, v in state.items():
        if k.startswith(prefix + "."):
            vals.append(v.detach().float().reshape(-1))
    a = torch.cat(vals)
    return {
        "n": int(a.numel()),
        "l2": float(torch.linalg.vector_norm(a)),
        "absmax": float(a.abs().max()),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "finite": bool(torch.isfinite(a).all()),
    }


def online_target_diff(state: dict, online: str, target: str) -> dict:
    ds = []
    for k, v in state.items():
        if k.startswith(online + "."):
            tk = target + k[len(online):]
            if tk not in state:
                continue
            ds.append((v.detach().float() - state[tk].detach().float()).reshape(-1))
    d = torch.cat(ds)
    return {
        "l2": float(torch.linalg.vector_norm(d)),
        "absmax": float(d.abs().max()),
        "finite": bool(torch.isfinite(d).all()),
    }


def log_trajectory() -> dict:
    records = [json.loads(x) for x in LOG_PATH.read_text().splitlines()]
    joint = [r for r in records if r.get("phase") == "joint_ccac"]

    def first_where(key, fn):
        for r in joint:
            v = float(r["metrics"][key])
            if fn(v):
                return {"step": int(r["step"]), "value": v}
        return None

    return {
        "total_records": len(records),
        "joint_records": len(joint),
        "first_joint_step": int(joint[0]["step"]),
        "last_joint_step": int(joint[-1]["step"]),
        "reward_q_first_positive": first_where("critic/loss/qr", lambda x: x > 0),
        "reward_q_gt_10": first_where("critic/loss/qr", lambda x: x > 10),
        "reward_q_gt_100": first_where("critic/loss/qr", lambda x: x > 100),
        "reward_q_gt_1000": first_where("critic/loss/qr", lambda x: x > 1000),
        "reward_critic_loss_gt_10": first_where("critic/loss/critic_loss", lambda x: x > 10),
        "reward_critic_loss_gt_100": first_where("critic/loss/critic_loss", lambda x: x > 100),
        "reward_critic_loss_gt_1000": first_where("critic/loss/critic_loss", lambda x: x > 1000),
        "actor_loss_first_negative": first_where("actor/loss/actor_loss", lambda x: x < 0),
        "cost_q_lt_1e_6": first_where("cost_critic/loss/qc", lambda x: x < 1e-6),
        "cost_q_lt_1e_12": first_where("cost_critic/loss/qc", lambda x: x < 1e-12),
        "final_metrics": joint[-1]["metrics"],
    }


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    ds = load_ccac_dataset(DATASET)

    report = {
        "version": "ccac_hvac_v3a_checkpoint_postmortem_v1",
        "role": "read-only final-checkpoint forensic diagnostic; no optimizer steps",
        "seed": SEED,
        "dataset": str(DATASET.relative_to(ROOT)),
        "dataset_sha256": sha256(DATASET),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "training_log_sha256": sha256(LOG_PATH),
        "configuration": {
            "reward_scale": REWARD_SCALE,
            "cost_scale": COST_SCALE,
            "gamma_r": GAMMA_R,
            "gamma_c": GAMMA_C,
            "audit_n": min(AUDIT_N, ds.n_transitions),
            "budget_n": min(BUDGET_N, ds.n_transitions),
            "gradient_n": min(GRAD_N, ds.n_transitions),
        },
    }

    report["dataset_structure"] = {
        "n_transitions": ds.n_transitions,
        "obs_shape": list(ds.observations.shape),
        "action_shape": list(ds.actions.shape),
        "unique_episodes": int(np.unique(ds.episode_ids).size),
        "done_count": int(np.asarray(ds.done, dtype=bool).sum()),
        "terminated_count": int(ds.terminated.sum()),
        "truncated_count": int(ds.truncated.sum()),
        "terminated_and_truncated_count": int(np.logical_and(ds.terminated, ds.truncated).sum()),
        "reward_raw": stats_np(ds.rewards),
        "reward_scaled": stats_np(ds.rewards * REWARD_SCALE),
        "cost_raw": stats_np(ds.costs),
        "cost_scaled": stats_np(ds.costs * COST_SCALE),
        "kappa_raw": stats_np(ds.cost_thresholds),
        "kappa_scaled": stats_np(ds.cost_thresholds * COST_SCALE),
        "action_abs": stats_np(np.abs(ds.actions)),
    }

    reward_rtg = discounted_rtg(ds.rewards * REWARD_SCALE, ds.episode_ids, GAMMA_R)
    cost_rtg = discounted_rtg(ds.costs * COST_SCALE, ds.episode_ids, GAMMA_C)
    report["return_references"] = {
        "discounted_reward_rtg": stats_np(reward_rtg),
        "undiscounted_cost_rtg": stats_np(cost_rtg),
        "max_abs_cost_rtg_minus_scaled_kappa": float(np.max(np.abs(cost_rtg - ds.cost_thresholds * COST_SCALE))),
    }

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
        tau=0.005,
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
    model.setup_optimizers(actor_lr=1e-4, critic_lr=1e-3, vae_lr=1e-3)

    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    state = ckpt["model_state"]
    report["parameter_groups"] = {
        p: param_group_stats(state, p)
        for p in [
            "actor", "critic", "cost_critic", "cvae", "classifier",
            "qc_lag", "actor_lag", "actor_old", "critic_old", "cost_critic_old",
        ]
    }
    report["online_target_parameter_diff"] = {
        "actor": online_target_diff(state, "actor", "actor_old"),
        "reward_critic": online_target_diff(state, "critic", "critic_old"),
        "cost_critic": online_target_diff(state, "cost_critic", "cost_critic_old"),
    }
    report["training_log_trajectory"] = log_trajectory()

    rng = np.random.default_rng(SEED)
    n_audit = min(AUDIT_N, ds.n_transitions)
    audit_idx = np.sort(rng.choice(ds.n_transitions, size=n_audit, replace=False))

    accum = {
        "reward_behavior_heads": [[] for _ in range(4)],
        "reward_policy_heads": [[] for _ in range(4)],
        "reward_target_heads": [[] for _ in range(4)],
        "cost_behavior_heads": [[] for _ in range(4)],
        "cost_policy_heads": [[] for _ in range(4)],
        "cost_target_heads": [[] for _ in range(4)],
        "cost_behavior_raw_logits": [[] for _ in range(4)],
        "cost_policy_raw_logits": [[] for _ in range(4)],
        "reward_behavior_min": [],
        "reward_policy_min": [],
        "reward_target_min": [],
        "cost_behavior_min": [],
        "cost_policy_min": [],
        "cost_target_min": [],
        "reward_backup": [],
        "cost_backup": [],
        "reward_empirical_rtg": [],
        "cost_empirical_rtg": [],
        "behavior_actions": [],
        "policy_actions": [],
        "kappa": [],
        "actor_lambda": [],
        "actor_reward_term": [],
        "actor_cost_term": [],
        "reward_behavior_winner": [],
        "reward_policy_winner": [],
        "cost_behavior_winner": [],
        "cost_policy_winner": [],
    }

    # Match training target semantics: current stochastic actor + target critics.
    torch.manual_seed(SEED)

    with torch.no_grad():
        for start in range(0, n_audit, CHUNK):
            ids = audit_idx[start:start + CHUNK]
            obs = torch.as_tensor(ds.observations[ids], dtype=torch.float32)
            next_obs = torch.as_tensor(ds.next_observations[ids], dtype=torch.float32)
            act = torch.as_tensor(ds.actions[ids], dtype=torch.float32)
            rew = torch.as_tensor(ds.rewards[ids] * REWARD_SCALE, dtype=torch.float32)
            cost = torch.as_tensor(ds.costs[ids] * COST_SCALE, dtype=torch.float32)
            kappa = torch.as_tensor(ds.cost_thresholds[ids] * COST_SCALE, dtype=torch.float32)
            next_kappa = torch.as_tensor(ds.next_cost_thresholds[ids] * COST_SCALE, dtype=torch.float32)
            done = torch.as_tensor(ds.done[ids], dtype=torch.float32)

            sc = torch.cat([obs, kappa[:, None]], dim=1)
            next_sc = torch.cat([next_obs, next_kappa[:, None]], dim=1)

            policy_act, _ = model._actor_forward(sc, deterministic=True, with_logprob=False)
            next_act, _ = model._actor_forward(next_sc, deterministic=False, with_logprob=True)

            rb_min, rb_heads = model.critic.predict(sc, act)
            rp_min, rp_heads = model.critic.predict(sc, policy_act)
            rt_min, rt_heads = model.critic_old.predict(next_sc, next_act)

            cb_min, cb_heads = model.cost_critic.predict(sc, act)
            cp_min, cp_heads = model.cost_critic.predict(sc, policy_act)
            ct_min, ct_heads = model.cost_critic_old.predict(next_sc, next_act)

            r_backup = rew + GAMMA_R * (1.0 - done) * rt_min
            c_backup = cost_bellman_backup(cost, ct_min, done, GAMMA_C)

            cost_b_raw = [
                q(torch.cat([sc, act], dim=-1)).squeeze(-1)
                for q in model.cost_critic.q_nets
            ]
            cost_p_raw = [
                q(torch.cat([sc, policy_act], dim=-1)).squeeze(-1)
                for q in model.cost_critic.q_nets
            ]

            log_lmbda = model.actor_lag(kappa[:, None]).squeeze().clamp(min=-20, max=model.max_lag)
            lmbda = log_lmbda.exp()
            reward_term = -rp_min
            cost_term = lmbda * (cp_min - kappa)

            for h in range(4):
                accum["reward_behavior_heads"][h].append(rb_heads[h].cpu().numpy())
                accum["reward_policy_heads"][h].append(rp_heads[h].cpu().numpy())
                accum["reward_target_heads"][h].append(rt_heads[h].cpu().numpy())
                accum["cost_behavior_heads"][h].append(cb_heads[h].cpu().numpy())
                accum["cost_policy_heads"][h].append(cp_heads[h].cpu().numpy())
                accum["cost_target_heads"][h].append(ct_heads[h].cpu().numpy())
                accum["cost_behavior_raw_logits"][h].append(cost_b_raw[h].cpu().numpy())
                accum["cost_policy_raw_logits"][h].append(cost_p_raw[h].cpu().numpy())

            accum["reward_behavior_min"].append(rb_min.cpu().numpy())
            accum["reward_policy_min"].append(rp_min.cpu().numpy())
            accum["reward_target_min"].append(rt_min.cpu().numpy())
            accum["cost_behavior_min"].append(cb_min.cpu().numpy())
            accum["cost_policy_min"].append(cp_min.cpu().numpy())
            accum["cost_target_min"].append(ct_min.cpu().numpy())
            accum["reward_backup"].append(r_backup.cpu().numpy())
            accum["cost_backup"].append(c_backup.cpu().numpy())
            accum["reward_empirical_rtg"].append(reward_rtg[ids])
            accum["cost_empirical_rtg"].append(cost_rtg[ids])
            accum["behavior_actions"].append(act.cpu().numpy())
            accum["policy_actions"].append(policy_act.cpu().numpy())
            accum["kappa"].append(kappa.cpu().numpy())
            accum["actor_lambda"].append(lmbda.cpu().numpy())
            accum["actor_reward_term"].append(reward_term.cpu().numpy())
            accum["actor_cost_term"].append(cost_term.cpu().numpy())
            accum["reward_behavior_winner"].append(torch.stack(rb_heads).argmin(dim=0).cpu().numpy())
            accum["reward_policy_winner"].append(torch.stack(rp_heads).argmin(dim=0).cpu().numpy())
            accum["cost_behavior_winner"].append(torch.stack(cb_heads).argmin(dim=0).cpu().numpy())
            accum["cost_policy_winner"].append(torch.stack(cp_heads).argmin(dim=0).cpu().numpy())

    def cat(name):
        return np.concatenate(accum[name], axis=0)

    for name in list(accum):
        if isinstance(accum[name], list) and accum[name] and isinstance(accum[name][0], list):
            accum[name] = [np.concatenate(x, axis=0) for x in accum[name]]
        elif isinstance(accum[name], list):
            accum[name] = np.concatenate(accum[name], axis=0)

    reward_backup = accum["reward_backup"]
    cost_backup = accum["cost_backup"]
    reward_beh = accum["reward_behavior_min"]
    reward_pol = accum["reward_policy_min"]
    cost_beh = accum["cost_behavior_min"]
    cost_pol = accum["cost_policy_min"]

    report["reward_critic"] = {
        "behavior_min_vs_current_bellman_backup": fit_stats(reward_beh, reward_backup),
        "policy_min": stats_np(reward_pol),
        "target_min": stats_np(accum["reward_target_min"]),
        "bellman_backup": stats_np(reward_backup),
        "behavior_min_vs_empirical_behavior_reward_rtg": fit_stats(reward_beh, accum["reward_empirical_rtg"]),
        "heads_behavior": [stats_np(x) for x in accum["reward_behavior_heads"]],
        "heads_policy": [stats_np(x) for x in accum["reward_policy_heads"]],
        "heads_target": [stats_np(x) for x in accum["reward_target_heads"]],
        "behavior_min_winner_fraction": [float(np.mean(accum["reward_behavior_winner"] == h)) for h in range(4)],
        "policy_min_winner_fraction": [float(np.mean(accum["reward_policy_winner"] == h)) for h in range(4)],
    }

    report["cost_critic"] = {
        "behavior_min_vs_current_bellman_backup": fit_stats(cost_beh, cost_backup),
        "policy_min": stats_np(cost_pol),
        "target_min": stats_np(accum["cost_target_min"]),
        "bellman_backup": stats_np(cost_backup),
        "behavior_min_vs_empirical_behavior_cost_rtg_reference": fit_stats(cost_beh, accum["cost_empirical_rtg"]),
        "heads_behavior_post_softplus": [stats_np(x) for x in accum["cost_behavior_heads"]],
        "heads_policy_post_softplus": [stats_np(x) for x in accum["cost_policy_heads"]],
        "heads_target_post_softplus": [stats_np(x) for x in accum["cost_target_heads"]],
        "heads_behavior_raw_logits": [stats_np(x) for x in accum["cost_behavior_raw_logits"]],
        "heads_policy_raw_logits": [stats_np(x) for x in accum["cost_policy_raw_logits"]],
        "behavior_min_winner_fraction": [float(np.mean(accum["cost_behavior_winner"] == h)) for h in range(4)],
        "policy_min_winner_fraction": [float(np.mean(accum["cost_policy_winner"] == h)) for h in range(4)],
    }

    behavior_actions = accum["behavior_actions"]
    policy_actions = accum["policy_actions"]
    action_delta = policy_actions - behavior_actions
    report["policy_support"] = {
        "behavior_abs": stats_np(np.abs(behavior_actions)),
        "policy_abs": stats_np(np.abs(policy_actions)),
        "absolute_action_difference": stats_np(np.abs(action_delta)),
        "policy_fraction_abs_gt_0p99": float(np.mean(np.abs(policy_actions) > 0.99)),
        "policy_fraction_abs_gt_0p999": float(np.mean(np.abs(policy_actions) > 0.999)),
        "behavior_fraction_abs_gt_0p99": float(np.mean(np.abs(behavior_actions) > 0.99)),
        "per_action_behavior_mean": [float(x) for x in behavior_actions.mean(axis=0)],
        "per_action_policy_mean": [float(x) for x in policy_actions.mean(axis=0)],
        "per_action_mean_abs_difference": [float(x) for x in np.abs(action_delta).mean(axis=0)],
    }

    report["actor_constraint"] = {
        "kappa": stats_np(accum["kappa"]),
        "lambda": stats_np(accum["actor_lambda"]),
        "reward_term_minus_qr": stats_np(accum["actor_reward_term"]),
        "cost_lagrangian_term": stats_np(accum["actor_cost_term"]),
        "mean_abs_reward_term": float(np.mean(np.abs(accum["actor_reward_term"]))),
        "mean_abs_cost_term": float(np.mean(np.abs(accum["actor_cost_term"]))),
        "mean_abs_cost_to_reward_ratio": float(
            np.mean(np.abs(accum["actor_cost_term"])) /
            max(np.mean(np.abs(accum["actor_reward_term"])), 1e-30)
        ),
    }

    # Fixed-budget deterministic policy sweep on the same observation sample.
    budget_ids = audit_idx[:min(BUDGET_N, n_audit)]
    obs_b = torch.as_tensor(ds.observations[budget_ids], dtype=torch.float32)
    budget_report = {}
    with torch.no_grad():
        for budget in [0.0, 0.0125, 0.025, 0.05]:
            b = torch.full((len(budget_ids),), float(budget), dtype=torch.float32)
            sc = torch.cat([obs_b, b[:, None]], dim=1)
            a, _ = model._actor_forward(sc, deterministic=True, with_logprob=False)
            a_np = a.cpu().numpy()
            budget_report[str(budget)] = {
                "mean_abs_action": float(np.mean(np.abs(a_np))),
                "fraction_abs_gt_0p99": float(np.mean(np.abs(a_np) > 0.99)),
                "fraction_abs_gt_0p999": float(np.mean(np.abs(a_np) > 0.999)),
                "per_action_mean": [float(x) for x in a_np.mean(axis=0)],
                "per_action_mean_abs": [float(x) for x in np.abs(a_np).mean(axis=0)],
            }
    report["final_budget_sweep"] = budget_report

    # One fixed read-only gradient diagnostic. No optimizer step is taken.
    grad_idx = audit_idx[:min(GRAD_N, n_audit)]
    obs = torch.as_tensor(ds.observations[grad_idx], dtype=torch.float32)
    next_obs = torch.as_tensor(ds.next_observations[grad_idx], dtype=torch.float32)
    act = torch.as_tensor(ds.actions[grad_idx], dtype=torch.float32)
    rew = torch.as_tensor(ds.rewards[grad_idx] * REWARD_SCALE, dtype=torch.float32)
    cost = torch.as_tensor(ds.costs[grad_idx] * COST_SCALE, dtype=torch.float32)
    kappa = torch.as_tensor(ds.cost_thresholds[grad_idx] * COST_SCALE, dtype=torch.float32)
    next_kappa = torch.as_tensor(ds.next_cost_thresholds[grad_idx] * COST_SCALE, dtype=torch.float32)
    done = torch.as_tensor(ds.done[grad_idx], dtype=torch.float32)
    sc = torch.cat([obs, kappa[:, None]], dim=1)
    next_sc = torch.cat([next_obs, next_kappa[:, None]], dim=1)

    model.train()

    # Reward critic gradient.
    model.critic.zero_grad(set_to_none=True)
    torch.manual_seed(SEED + 1)
    _, q_list = model.critic.predict(sc, act)
    with torch.no_grad():
        next_a, _ = model._actor_forward(next_sc, False, True)
        q_targ, _ = model.critic_old.predict(next_sc, next_a)
        q_backup = rew + GAMMA_R * (1.0 - done) * q_targ
    q_loss = model.critic.loss(q_backup, q_list)
    q_loss.backward()
    reward_grad = grad_norm(model.critic.parameters())
    model.critic.zero_grad(set_to_none=True)

    # Cost critic gradient.
    model.cost_critic.zero_grad(set_to_none=True)
    torch.manual_seed(SEED + 2)
    _, qc_list = model.cost_critic.predict(sc, act)
    with torch.no_grad():
        next_a, _ = model._actor_forward(next_sc, False, True)
        qc_targ, _ = model.cost_critic_old.predict(next_sc, next_a)
        qc_backup = cost_bellman_backup(cost, qc_targ, done, GAMMA_C)
    qc_loss = model.cost_critic.loss(qc_backup, qc_list).mean()
    qc_loss.backward()
    cost_grad = grad_norm(model.cost_critic.parameters())
    model.cost_critic.zero_grad(set_to_none=True)

    # Actor gradient under the actual actor objective.
    for p in model.critic.parameters():
        p.requires_grad = False
    for p in model.cost_critic.parameters():
        p.requires_grad = False
    model.actor.zero_grad(set_to_none=True)
    torch.manual_seed(SEED + 3)
    pi, _ = model._actor_forward(sc, False, True)
    qr_pi, _ = model.critic.predict(sc, pi)
    qc_pi, _ = model.cost_critic.predict(sc, pi)
    log_lmbda = model.actor_lag(kappa[:, None]).squeeze().clamp(min=-20, max=model.max_lag)
    lmbda = log_lmbda.exp().detach()
    actor_loss = (-qr_pi + lmbda * (qc_pi - kappa)).mean()
    actor_loss.backward()
    actor_grad = grad_norm(model.actor.parameters())
    model.actor.zero_grad(set_to_none=True)
    for p in model.critic.parameters():
        p.requires_grad = True
    for p in model.cost_critic.parameters():
        p.requires_grad = True

    report["read_only_gradient_diagnostic"] = {
        "n": len(grad_idx),
        "reward_critic_loss": float(q_loss.detach()),
        "reward_critic_gradient": reward_grad,
        "cost_critic_loss": float(qc_loss.detach()),
        "cost_critic_gradient": cost_grad,
        "actor_loss": float(actor_loss.detach()),
        "actor_gradient": actor_grad,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    print("=" * 88)
    print("CCAC-HVAC V3-A FINAL CHECKPOINT POSTMORTEM")
    print("=" * 88)
    print("dataset transitions:", ds.n_transitions)
    print("episodes:", report["dataset_structure"]["unique_episodes"])
    print("terminated/truncated/both:",
          report["dataset_structure"]["terminated_count"],
          report["dataset_structure"]["truncated_count"],
          report["dataset_structure"]["terminated_and_truncated_count"])
    print()
    print("parameter L2 norms:")
    print(" actor        :", report["parameter_groups"]["actor"]["l2"])
    print(" reward critic:", report["parameter_groups"]["critic"]["l2"])
    print(" cost critic  :", report["parameter_groups"]["cost_critic"]["l2"])
    print()
    print("failure onset:")
    for k, v in report["training_log_trajectory"].items():
        if isinstance(v, dict) and "step" in v:
            print(f" {k}: step={v['step']} value={v['value']}")
    print()
    print("reward critic:")
    print(" behavior Q mean:", report["reward_critic"]["behavior_min_vs_current_bellman_backup"]["prediction"]["mean"])
    print(" Bellman backup mean:", report["reward_critic"]["bellman_backup"]["mean"])
    print(" Bellman backup max:", report["reward_critic"]["bellman_backup"]["max"])
    print()
    print("cost critic:")
    print(" behavior Q mean:", report["cost_critic"]["behavior_min_vs_current_bellman_backup"]["prediction"]["mean"])
    print(" Bellman backup mean:", report["cost_critic"]["bellman_backup"]["mean"])
    print(" min-head winner fractions (behavior):", report["cost_critic"]["behavior_min_winner_fraction"])
    print(" raw-logit means:", [x["mean"] for x in report["cost_critic"]["heads_behavior_raw_logits"]])
    print()
    print("policy:")
    print(" behavior mean |a|:", report["policy_support"]["behavior_abs"]["mean"])
    print(" policy mean |a|:", report["policy_support"]["policy_abs"]["mean"])
    print(" policy frac |a|>.99:", report["policy_support"]["policy_fraction_abs_gt_0p99"])
    print(" mean |policy-behavior|:", report["policy_support"]["absolute_action_difference"]["mean"])
    print()
    print("actor constraint balance:")
    print(" mean |reward term|:", report["actor_constraint"]["mean_abs_reward_term"])
    print(" mean |cost term|  :", report["actor_constraint"]["mean_abs_cost_term"])
    print(" cost/reward ratio :", report["actor_constraint"]["mean_abs_cost_to_reward_ratio"])
    print()
    print("gradient norms (read-only; no optimizer step):")
    print(" reward critic:", report["read_only_gradient_diagnostic"]["reward_critic_gradient"])
    print(" cost critic  :", report["read_only_gradient_diagnostic"]["cost_critic_gradient"])
    print(" actor        :", report["read_only_gradient_diagnostic"]["actor_gradient"])
    print()
    print("report:", OUT)
    print("SHA256:", sha256(OUT))
    print("POSTMORTEM: COMPLETE")


if __name__ == "__main__":
    main()
