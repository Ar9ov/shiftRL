#!/usr/bin/env python3
"""
CCAC-HVAC V3-B cost-scale / Softplus numerical preflight.

Purpose
-------
Read-only with respect to project checkpoints and training artifacts.
This script performs fresh, isolated cost-to-go regression experiments to
test whether the HVAC cost scaling makes the reference CCAC Softplus cost
critic numerically ill-conditioned.

It DOES NOT:
- modify V1/V2/V3/V3-A source,
- load/overwrite final_model.pt,
- run the actor,
- run simulator/validation/test,
- authorize a full training run.

Variants
--------
A: cost_scale = 1/288      (V3-A)
B: cost_scale = 1/14.4     (budget normalized to 1)
C: cost_scale = 1          (raw cumulative-cost scale)

For each variant we train an exact-shape reference-style 4-head cost critic
(17 -> 256 -> 256 -> 1 per head; ReLU hidden layers; Softplus scalar output)
directly against dataset-derived remaining cumulative cost kappa.

This isolates representation + scale from actor/bootstrapping/OOD coupling.
"""

from __future__ import annotations

import json
import math
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shiftsafe.ccac_adapter import load_ccac_dataset


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "offline_v1" / "high.npz"
OUT = ROOT / "results" / "ccac_v3b_cost_scale_preflight_v1.json"

SEED = 0
BATCH = 512
UPDATES = 5000
LR = 1e-3
NUM_Q = 4
HIDDEN = (256, 256)
CHECKPOINTS = {0, 100, 500, 1000, 2500, 5000}

SCALES = {
    "v3a_1_over_288": 1.0 / 288.0,
    "budget_to_1": 1.0 / 14.4,
    "raw_cost_scale_1": 1.0,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class RefSoftplusCostCritic(nn.Module):
    """Reference-shape CCAC cost critic used only for this isolated diagnostic."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.q_nets = nn.ModuleList()
        for _ in range(NUM_Q):
            self.q_nets.append(
                nn.Sequential(
                    nn.Linear(input_dim, HIDDEN[0]),
                    nn.ReLU(),
                    nn.Linear(HIDDEN[0], HIDDEN[1]),
                    nn.ReLU(),
                    nn.Linear(HIDDEN[1], 1),
                )
            )

    def raw_heads(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [q(x).squeeze(-1) for q in self.q_nets]

    def heads(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [F.softplus(z) for z in self.raw_heads(x)]


def tensor_stats(x: torch.Tensor) -> dict:
    a = x.detach().double().cpu().numpy().reshape(-1)
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "min": float(np.min(a)),
        "p01": float(np.quantile(a, 0.01)),
        "p05": float(np.quantile(a, 0.05)),
        "median": float(np.median(a)),
        "p95": float(np.quantile(a, 0.95)),
        "p99": float(np.quantile(a, 0.99)),
        "max": float(np.max(a)),
    }


def corrcoef(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.detach().double().cpu().numpy().reshape(-1)
    y = b.detach().double().cpu().numpy().reshape(-1)
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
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


def inverse_softplus(y: np.ndarray) -> np.ndarray:
    """Stable inverse of softplus for y > 0."""
    y = np.asarray(y, dtype=np.float64)
    # log(exp(y)-1), stable for small y via expm1.
    return np.log(np.expm1(y))


def evaluate(model, x_all, y_all):
    model.eval()
    with torch.no_grad():
        raw = model.raw_heads(x_all)
        qs = [F.softplus(z) for z in raw]
        stack = torch.stack(qs, dim=0)
        q_min = stack.min(dim=0).values
        q_mean = stack.mean(dim=0)

        mse_heads = [
            float(F.mse_loss(q, y_all).item())
            for q in qs
        ]

        raw_all = torch.cat(raw)
        out = {
            "target": tensor_stats(y_all),
            "q_min": tensor_stats(q_min),
            "q_mean": tensor_stats(q_mean),
            "q_min_corr_target": corrcoef(q_min, y_all),
            "q_mean_corr_target": corrcoef(q_mean, y_all),
            "head_mse": mse_heads,
            "raw_head_means": [float(z.mean().item()) for z in raw],
            "raw_head_mins": [float(z.min().item()) for z in raw],
            "raw_head_p01": [
                float(torch.quantile(z, 0.01).item()) for z in raw
            ],
            "raw_frac_lt_minus_10": [
                float((z < -10).float().mean().item()) for z in raw
            ],
            "raw_frac_lt_minus_20": [
                float((z < -20).float().mean().item()) for z in raw
            ],
            "raw_frac_lt_minus_50": [
                float((z < -50).float().mean().item()) for z in raw
            ],
            "all_raw": tensor_stats(raw_all),
        }
    model.train()
    return out


def main():
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 8)))
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = load_ccac_dataset(DATA)
    assert ds.n_transitions == 73728
    assert ds.obs_dim == 10
    assert ds.action_dim == 6

    # Input matches reference conditioned cost critic:
    # [state(10), kappa(1), action(6)] = 17
    obs = torch.as_tensor(ds.observations, dtype=torch.float32)
    act = torch.as_tensor(ds.actions, dtype=torch.float32)
    raw_kappa = torch.as_tensor(ds.cost_thresholds, dtype=torch.float32)

    # Freeze one common initialization and one common sample-index sequence.
    input_dim = 17
    base = RefSoftplusCostCritic(input_dim)
    initial_state = deepcopy(base.state_dict())

    rng = np.random.RandomState(SEED)
    sample_indices = [
        rng.choice(ds.n_transitions, size=BATCH, replace=True)
        for _ in range(UPDATES)
    ]

    report = {
        "version": "ccac_v3b_cost_scale_preflight_v1",
        "purpose": (
            "isolated reference-Softplus cost-to-go regression; "
            "no actor, no Bellman bootstrap, no OOD penalty"
        ),
        "dataset": str(DATA.relative_to(ROOT)),
        "dataset_sha256": sha256(DATA),
        "seed": SEED,
        "batch_size": BATCH,
        "updates": UPDATES,
        "lr": LR,
        "architecture": {
            "input_dim": input_dim,
            "hidden": list(HIDDEN),
            "num_q": NUM_Q,
            "hidden_activation": "ReLU",
            "output": "Softplus",
        },
        "raw_kappa": tensor_stats(raw_kappa),
        "variants": {},
    }

    for name, scale in SCALES.items():
        # Reset all RNG and weights so scale is the only intended difference.
        np.random.seed(SEED)
        torch.manual_seed(SEED)

        model = RefSoftplusCostCritic(input_dim)
        model.load_state_dict(initial_state)
        opt = torch.optim.Adam(model.parameters(), lr=LR)

        kappa = raw_kappa * float(scale)
        sc = torch.cat([obs, kappa[:, None]], dim=1)
        x_all = torch.cat([sc, act], dim=1)
        y_all = kappa

        pos = y_all[y_all > 0].detach().double().cpu().numpy()
        inv = {}
        if pos.size:
            for q in (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99):
                yq = float(np.quantile(pos, q))
                inv[str(q)] = {
                    "target": yq,
                    "inverse_softplus_logit": float(inverse_softplus(np.array([yq]))[0]),
                }

        variant = {
            "scale": float(scale),
            "internal_budget_for_raw_14p4": float(14.4 * scale),
            "positive_target_fraction": float((y_all > 0).float().mean().item()),
            "inverse_softplus_positive_quantiles": inv,
            "trajectory": {},
        }

        # Evaluate before any update.
        variant["trajectory"]["0"] = evaluate(model, x_all, y_all)

        for step, idx_np in enumerate(sample_indices, 1):
            idx = torch.as_tensor(idx_np, dtype=torch.long)
            xb = x_all[idx]
            yb = y_all[idx]

            qs = model.heads(xb)
            loss = sum(F.mse_loss(q, yb) for q in qs)

            opt.zero_grad()
            loss.backward()
            g = grad_norm(model)

            if not math.isfinite(float(loss.item())) or not g["finite"]:
                variant["failed_at_step"] = step
                variant["failure_reason"] = "non-finite loss/gradient"
                break

            opt.step()

            if step in CHECKPOINTS:
                e = evaluate(model, x_all, y_all)
                e["batch_loss_before_step"] = float(loss.item())
                e["batch_grad_norm_before_step"] = g
                variant["trajectory"][str(step)] = e

        report["variants"][name] = variant

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    print("=" * 88)
    print("CCAC V3-B COST-SCALE / SOFTPLUS PREFLIGHT")
    print("=" * 88)
    print("dataset:", ds.n_transitions, "transitions")
    print("positive kappa fraction:", float((raw_kappa > 0).float().mean().item()))
    print()

    for name, v in report["variants"].items():
        last_key = max(v["trajectory"], key=lambda s: int(s))
        last = v["trajectory"][last_key]
        print(name)
        print("  scale:", v["scale"])
        print("  internal budget:", v["internal_budget_for_raw_14p4"])
        print("  final step:", last_key)
        print("  q_min mean:", last["q_min"]["mean"])
        print("  q_min corr target:", last["q_min_corr_target"])
        print("  raw head means:", last["raw_head_means"])
        print("  raw frac <-20:", last["raw_frac_lt_minus_20"])
        if "batch_grad_norm_before_step" in last:
            print("  grad L2:", last["batch_grad_norm_before_step"]["l2"])
        print()

    print("report:", OUT)
    print("SHA256:", sha256(OUT))
    print("PREFLIGHT: COMPLETE")


if __name__ == "__main__":
    main()
