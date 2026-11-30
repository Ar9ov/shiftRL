#!/usr/bin/env python3
"""
CCAC-HVAC V3-B cost Bellman mechanism preflight.

Read-only with respect to existing project checkpoints/results.
Creates fresh cost critics only.

Question
--------
Why did the V3-A cost critic collapse in coupled training even though the
same Softplus architecture can directly fit scaled kappa?

This preflight isolates:
  1) target-action source:
       - dataset successor/behavior action
       - frozen freshly initialized CCAC actor
       - frozen final V3-A actor
  2) target ensemble aggregation:
       - minimum across target heads (reference CCAC)
       - mean across target heads (diagnostic control)

All variants use:
  - cost_scale = 1/288 (unchanged from V3-A)
  - gamma_c = 1.0
  - 4 Softplus cost-Q heads
  - hidden sizes 256,256
  - Adam lr=1e-3
  - Polyak tau=0.005
  - dataset actions for the online Bellman regression
  - identical initial critic weights and identical sampled batches

There is NO reward critic training, NO actor training, NO OOD cost penalty,
NO simulator, validation, or test access.

Interpretation
--------------
- If behavior_min collapses: actor OOD is not necessary; the Bellman/min
  dynamics themselves are sufficient.
- If behavior_min is healthy but final_actor_min collapses: policy target
  actions are a strong mechanism.
- If behavior_min collapses but behavior_mean stays healthy: min aggregation
  is a strong mechanism.
- If all remain healthy: collapse requires co-adaptation with actor/reward
  training, so the next sentinel must reintroduce coupling incrementally.
"""

from __future__ import annotations

import json
import math
import random
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac
from shiftsafe.ccac_hvac_v2 import adapt_ccac_signed_reward
from shiftsafe.ccac_hvac_v3 import adapt_ccac_separate_cost_gamma
from shiftsafe.ccac_hvac_v3a_bellman_only import adapt_ccac_cost_bellman_only


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "offline_v1" / "high.npz"
REFERENCE_OSRL = ROOT / "references" / "shiftsafe_v1" / "CCAC" / "OSRL"
FINAL_CHECKPOINT = ROOT / "results" / "ccac_hvac_v3a" / "high_seed0" / "final_model.pt"
OUT = ROOT / "results" / "ccac_v3b_cost_bellman_mechanism_preflight_v1.json"

SEED = 20261102
BATCH = 512
UPDATES = 15000
LR = 1e-3
TAU = 0.005
GAMMA_C = 1.0
COST_SCALE = 1.0 / 288.0
NUM_Q = 4
HIDDEN = (256, 256)
LOG_EVERY = 500

VARIANTS = [
    ("behavior_min", "behavior", "min"),
    ("initial_actor_min", "initial_actor", "min"),
    ("final_actor_min", "final_actor", "min"),
    ("behavior_mean", "behavior", "mean"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stats(x: torch.Tensor | np.ndarray) -> dict:
    if torch.is_tensor(x):
        a = x.detach().double().cpu().numpy().reshape(-1)
    else:
        a = np.asarray(x, dtype=np.float64).reshape(-1)
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "min": float(np.min(a)),
        "median": float(np.median(a)),
        "p95": float(np.quantile(a, 0.95)),
        "p99": float(np.quantile(a, 0.99)),
        "max": float(np.max(a)),
    }


def corr(a: torch.Tensor, b: torch.Tensor) -> float | None:
    x = a.detach().double().cpu().numpy().reshape(-1)
    y = b.detach().double().cpu().numpy().reshape(-1)
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def grad_norm(model: nn.Module) -> dict:
    sq = 0.0
    mx = 0.0
    n = 0
    finite = True
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        finite = finite and bool(torch.isfinite(g).all())
        sq += float(torch.sum(g.double() ** 2).item())
        mx = max(mx, float(g.abs().max().item()))
        n += 1
    return {
        "l2": float(math.sqrt(sq)),
        "absmax": float(mx),
        "tensors_with_grad": int(n),
        "finite": bool(finite),
    }


class RefSoftplusCostCritic(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.q_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, HIDDEN[0]),
                nn.ReLU(),
                nn.Linear(HIDDEN[0], HIDDEN[1]),
                nn.ReLU(),
                nn.Linear(HIDDEN[1], 1),
            )
            for _ in range(NUM_Q)
        ])

    def raw_heads(self, x):
        return [q(x).squeeze(-1) for q in self.q_nets]

    def heads(self, x):
        return [F.softplus(z) for z in self.raw_heads(x)]


@torch.no_grad()
def soft_update(target: nn.Module, online: nn.Module, tau: float):
    for tp, p in zip(target.parameters(), online.parameters()):
        tp.data.copy_(tau * p.data + (1.0 - tau) * tp.data)


def aggregate(heads: list[torch.Tensor], mode: str) -> torch.Tensor:
    stack = torch.stack(heads, dim=0)
    if mode == "min":
        return stack.min(dim=0).values
    if mode == "mean":
        return stack.mean(dim=0)
    raise ValueError(mode)


def build_next_behavior_actions(ds) -> np.ndarray:
    next_a = np.zeros_like(ds.actions, dtype=np.float32)
    n = ds.n_transitions
    for i in range(n):
        if ds.done[i]:
            next_a[i] = 0.0
        else:
            j = i + 1
            if j >= n or ds.episode_ids[j] != ds.episode_ids[i]:
                raise RuntimeError(f"broken successor layout at transition {i}")
            next_a[i] = ds.actions[j]
    return next_a


def build_frozen_actors(ds):
    state_min = ds.observations.min(axis=0).astype(np.float32)
    state_max = ds.observations.max(axis=0).astype(np.float32)

    # One deterministic fresh reference actor.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    CCAC = load_reference_ccac(REFERENCE_OSRL)
    fresh = CCAC(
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
        gamma=0.99,
        tau=TAU,
        beta=0.5,
        num_q=4,
        num_qc=4,
        ood_threshold=0.5,
        max_lag=5.0,
        episode_len=288,
        device="cpu",
    )
    fresh_actor = deepcopy(fresh.actor).eval()

    # Exact final V3-A actor.
    final = CCAC(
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
        gamma=0.99,
        tau=TAU,
        beta=0.5,
        num_q=4,
        num_qc=4,
        ood_threshold=0.5,
        max_lag=5.0,
        episode_len=288,
        device="cpu",
    )
    final = adapt_ccac_signed_reward(final)
    final = adapt_ccac_separate_cost_gamma(final, gamma_c=1.0)
    final = adapt_ccac_cost_bellman_only(final)
    ckpt = torch.load(FINAL_CHECKPOINT, map_location="cpu", weights_only=True)
    final.load_state_dict(ckpt["model_state"], strict=True)
    final_actor = deepcopy(final.actor).eval()

    return fresh_actor, final_actor


def actor_actions(actor, obs, kappa):
    sc = torch.cat([obs, kappa[:, None]], dim=1)
    # Deterministic mean action: eliminates action-sampling noise in this
    # mechanism diagnostic while keeping the exact learned actor mapping.
    a, _ = actor(sc, deterministic=True, with_logprob=False)
    return a


def evaluate(model, target, x_all, y_kappa):
    model.eval()
    target.eval()
    with torch.no_grad():
        raw = model.raw_heads(x_all)
        heads = [F.softplus(z) for z in raw]
        stack = torch.stack(heads, dim=0)
        q_min = stack.min(dim=0).values
        q_mean = stack.mean(dim=0)

        raw_t = target.raw_heads(x_all)
        heads_t = [F.softplus(z) for z in raw_t]
        stack_t = torch.stack(heads_t, dim=0)

        out = {
            "q_min": stats(q_min),
            "q_mean": stats(q_mean),
            "q_min_corr_kappa": corr(q_min, y_kappa),
            "q_mean_corr_kappa": corr(q_mean, y_kappa),
            "raw_head_means": [float(z.mean()) for z in raw],
            "raw_head_mins": [float(z.min()) for z in raw],
            "raw_frac_lt_minus_10": [float((z < -10).float().mean()) for z in raw],
            "raw_frac_lt_minus_20": [float((z < -20).float().mean()) for z in raw],
            "raw_frac_lt_minus_50": [float((z < -50).float().mean()) for z in raw],
            "target_q_min_mean": float(stack_t.min(dim=0).values.mean()),
            "target_q_mean_mean": float(stack_t.mean(dim=0).mean()),
        }
    model.train()
    return out


def main():
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 8)))
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = load_ccac_dataset(DATA)
    assert ds.n_transitions == 73728
    assert ds.obs_dim == 10
    assert ds.action_dim == 6

    obs = torch.as_tensor(ds.observations, dtype=torch.float32)
    next_obs = torch.as_tensor(ds.next_observations, dtype=torch.float32)
    act = torch.as_tensor(ds.actions, dtype=torch.float32)
    cost = torch.as_tensor(ds.costs * COST_SCALE, dtype=torch.float32)
    kappa = torch.as_tensor(ds.cost_thresholds * COST_SCALE, dtype=torch.float32)
    next_kappa = torch.as_tensor(ds.next_cost_thresholds * COST_SCALE, dtype=torch.float32)
    done = torch.as_tensor(ds.done, dtype=torch.float32)

    next_behavior = torch.as_tensor(build_next_behavior_actions(ds), dtype=torch.float32)
    fresh_actor, final_actor = build_frozen_actors(ds)

    with torch.no_grad():
        next_initial_actor = actor_actions(fresh_actor, next_obs, next_kappa)
        next_final_actor = actor_actions(final_actor, next_obs, next_kappa)

    sc = torch.cat([obs, kappa[:, None]], dim=1)
    x_current = torch.cat([sc, act], dim=1)

    input_dim = x_current.shape[1]
    assert input_dim == 17

    # Common critic initialization.
    torch.manual_seed(SEED + 100)
    base = RefSoftplusCostCritic(input_dim)
    base_state = deepcopy(base.state_dict())

    rng = np.random.RandomState(SEED + 200)
    sample_indices = [
        rng.choice(ds.n_transitions, size=BATCH, replace=True)
        for _ in range(UPDATES)
    ]

    report = {
        "version": "ccac_v3b_cost_bellman_mechanism_preflight_v1",
        "dataset": str(DATA.relative_to(ROOT)),
        "dataset_sha256": sha256(DATA),
        "final_checkpoint_sha256": sha256(FINAL_CHECKPOINT),
        "seed": SEED,
        "updates": UPDATES,
        "batch_size": BATCH,
        "lr": LR,
        "tau": TAU,
        "gamma_c": GAMMA_C,
        "cost_scale": COST_SCALE,
        "variants": {},
        "fixed_target_action_support": {
            "behavior_next_mean_abs": float(next_behavior.abs().mean()),
            "initial_actor_mean_abs": float(next_initial_actor.abs().mean()),
            "final_actor_mean_abs": float(next_final_actor.abs().mean()),
            "final_actor_frac_abs_gt_0p99": float((next_final_actor.abs() > 0.99).float().mean()),
        },
    }

    sources = {
        "behavior": next_behavior,
        "initial_actor": next_initial_actor,
        "final_actor": next_final_actor,
    }

    for name, action_source, agg_mode in VARIANTS:
        torch.manual_seed(SEED + 300)
        model = RefSoftplusCostCritic(input_dim)
        model.load_state_dict(base_state)
        target = deepcopy(model).eval()
        opt = torch.optim.Adam(model.parameters(), lr=LR)

        fixed_next_action = sources[action_source]
        next_sc = torch.cat([next_obs, next_kappa[:, None]], dim=1)
        x_next_all = torch.cat([next_sc, fixed_next_action], dim=1)

        trajectory = {}
        failed = None

        # Evaluate initial state.
        trajectory["0"] = evaluate(model, target, x_current, kappa)

        for step, idx_np in enumerate(sample_indices, 1):
            idx = torch.as_tensor(idx_np, dtype=torch.long)

            xb = x_current[idx]
            xnb = x_next_all[idx]
            cb = cost[idx]
            db = done[idx]

            online_heads = model.heads(xb)

            with torch.no_grad():
                target_heads = target.heads(xnb)
                qt = aggregate(target_heads, agg_mode)
                backup = cb + GAMMA_C * (1.0 - db) * qt

            loss = sum(F.mse_loss(q, backup) for q in online_heads)

            opt.zero_grad()
            loss.backward()
            g = grad_norm(model)

            if not math.isfinite(float(loss.item())) or not g["finite"]:
                failed = {
                    "step": step,
                    "reason": "non-finite loss or gradient",
                    "loss": float(loss.item()),
                    "gradient": g,
                }
                break

            opt.step()
            soft_update(target, model, TAU)

            if step % LOG_EVERY == 0 or step == 1 or step == UPDATES:
                ev = evaluate(model, target, x_current, kappa)

                with torch.no_grad():
                    audit_ids = torch.arange(min(8192, ds.n_transitions))
                    t_heads = target.heads(x_next_all[audit_ids])
                    tq = aggregate(t_heads, agg_mode)
                    bu = (
                        cost[audit_ids]
                        + GAMMA_C * (1.0 - done[audit_ids]) * tq
                    )
                ev["bellman_backup"] = stats(bu)
                ev["batch_loss_before_step"] = float(loss.item())
                ev["batch_gradient_before_step"] = g
                trajectory[str(step)] = ev

                # Fail fast if we reproduce the known collapse.
                raw_means = ev["raw_head_means"]
                if max(raw_means) < -20.0:
                    failed = {
                        "step": step,
                        "reason": "all head mean logits below -20",
                    }
                    break

        report["variants"][name] = {
            "target_action_source": action_source,
            "target_aggregation": agg_mode,
            "trajectory": trajectory,
            "failed": failed,
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    print("=" * 88)
    print("CCAC V3-B COST BELLMAN MECHANISM PREFLIGHT")
    print("=" * 88)
    print("dataset:", ds.n_transitions, "transitions")
    print("cost_scale:", COST_SCALE)
    print("gamma_c:", GAMMA_C)
    print("fixed next-action support:")
    for k, v in report["fixed_target_action_support"].items():
        print(f"  {k}: {v}")
    print()

    for name, result in report["variants"].items():
        traj = result["trajectory"]
        last_key = max(traj, key=lambda x: int(x))
        last = traj[last_key]
        print(name)
        print("  target action:", result["target_action_source"])
        print("  aggregation:", result["target_aggregation"])
        print("  final logged step:", last_key)
        print("  q_min mean:", last["q_min"]["mean"])
        print("  q_min corr kappa:", last["q_min_corr_kappa"])
        print("  raw head means:", last["raw_head_means"])
        print("  raw frac <-20:", last["raw_frac_lt_minus_20"])
        print("  backup mean:", last.get("bellman_backup", {}).get("mean"))
        print("  failed:", result["failed"])
        print()

    print("report:", OUT)
    print("SHA256:", sha256(OUT))
    print("PREFLIGHT: COMPLETE")


if __name__ == "__main__":
    main()
