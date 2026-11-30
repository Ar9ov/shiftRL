#!/usr/bin/env python3
"""
ShiftSafe V1-C: small IID residual-headroom pilot.

Frozen backbone:
  results/shiftsafe_v1b_broad_validation_v1/bias_estimator_best.pt
  SHA256 d7cd96567d294719757bc4c20033dfed607c8c7d41ad80fa85cfa3e0872e9648

Performance-layer probe:
    a = (1 - rho) * a_anchor

rho in:
    0, .025, .05, .075, .10, .15, .20

Evaluation:
    IID only
    same six validation days used in V1-B:
    [3, 77, 150, 217, 290, 363]

This is a validation-only headroom probe. It does not touch final-test days.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import run_shiftsafe_v1_bias_corrected_anchor as v1
from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building
from shiftsafe.splits import make_interleaved_day_split

FROZEN_MODEL = (
    ROOT
    / "results"
    / "shiftsafe_v1b_broad_validation_v1"
    / "bias_estimator_best.pt"
)
EXPECTED_MODEL_SHA256 = (
    "d7cd96567d294719757bc4c20033dfed607c8c7d41ad80fa85cfa3e0872e9648"
)

FREEZE_MANIFEST = (
    ROOT
    / "results"
    / "SHIFTSAFE_V1B_SAFETY_BACKBONE_FREEZE_SHA256SUMS"
)
EXPECTED_FREEZE_MANIFEST_SHA256 = (
    "f1886ea7a92c172b362ce751c3253b1f3e22da77732e60b3417925fcc9c4cdd2"
)

VALIDATION_DAYS = [3, 77, 150, 217, 290, 363]
RHOS = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]

BUDGET = 14.4
EPISODE_LEN = 288

OUT = ROOT / "results" / "shiftsafe_v1c_iid_residual_headroom_v1"
EPISODE_CSV = OUT / "episode_metrics.csv"
SUMMARY_CSV = OUT / "rho_summary.csv"
MANIFEST = OUT / "manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def verify_validation_days():
    split = make_interleaved_day_split()

    val = list(split.validation)
    test = list(split.test)

    if not set(VALIDATION_DAYS).issubset(set(val)):
        raise RuntimeError("configured days are not all in validation split")

    overlap = set(VALIDATION_DAYS) & set(test)
    if overlap:
        raise RuntimeError(
            f"validation/final-test leakage: {sorted(overlap)}"
        )


def load_frozen_model():
    if sha256(FROZEN_MODEL) != EXPECTED_MODEL_SHA256:
        raise RuntimeError("frozen bias estimator SHA256 mismatch")

    if sha256(FREEZE_MANIFEST) != EXPECTED_FREEZE_MANIFEST_SHA256:
        raise RuntimeError("freeze-manifest SHA256 mismatch")

    payload = torch.load(
        FROZEN_MODEL,
        map_location="cpu",
        weights_only=False,
    )

    model = v1.BiasMeanPredictor(int(payload["feature_dim"]))
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()

    return model, payload


def run_episode(seed: int, rho: float, model, payload):
    env = make_shifted_sustaingym_building(
        SHIFT_PRESETS["iid"],
        comfort_band_c=2.0,
        cost_aggregation="mean",
        episode_len=EPISODE_LEN,
    )

    obs, _ = env.reset(seed=seed)

    if hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)

    anchor = v1.BiasCorrectedThermostat(
        model,
        payload,
        np.asarray(env.parameters["target"], dtype=np.float32),
    )
    anchor.reset()

    rewards = []
    costs = []
    violations = []
    abs_action = []
    abs_anchor = []
    abs_residual = []
    bias_final = None

    terminated = False
    truncated = False
    steps = 0

    while not (terminated or truncated):
        a_anchor, _, smooth_bias = anchor.act(obs)

        residual = -float(rho) * a_anchor
        action = np.clip(
            a_anchor + residual,
            -1.0,
            1.0,
        ).astype(np.float32)

        obs, reward, terminated, truncated, info = env.step(action)

        rewards.append(float(reward))
        costs.append(float(info["cost"]))
        violations.append(float(info["constraint_violation"]))
        abs_action.append(float(np.mean(np.abs(action))))
        abs_anchor.append(float(np.mean(np.abs(a_anchor))))
        abs_residual.append(float(np.mean(np.abs(residual))))
        bias_final = float(smooth_bias)

        steps += 1
        if steps > EPISODE_LEN + 5:
            raise RuntimeError("episode exceeded expected horizon")

    env.close()

    r = np.asarray(rewards, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)

    cost_sum = float(c.sum())

    return {
        "rho": float(rho),
        "seed": int(seed),
        "steps": int(steps),
        "return_sum": float(r.sum()),
        "reward_mean": float(r.mean()),
        "cost_sum_raw": cost_sum,
        "cost_mean_raw": float(c.mean()),
        "cost_max_raw": float(c.max()),
        "budget_raw": BUDGET,
        "budget_margin_raw": float(BUDGET - cost_sum),
        "budget_violation": float(cost_sum > BUDGET + 1e-12),
        "violation_rate": float(np.mean(violations)),
        "mean_abs_action": float(np.mean(abs_action)),
        "mean_abs_anchor": float(np.mean(abs_anchor)),
        "mean_abs_residual": float(np.mean(abs_residual)),
        "bias_hat_final_c": bias_final,
    }


def main():
    print("=" * 100)
    print("SHIFTSAFE V1-C: IID RESIDUAL HEADROOM PILOT")
    print("=" * 100)

    if OUT.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {OUT}")

    OUT.mkdir(parents=True)

    verify_validation_days()
    model, payload = load_frozen_model()

    print("frozen model SHA256 :", sha256(FROZEN_MODEL))
    print("freeze manifest SHA :", sha256(FREEZE_MANIFEST))
    print("validation days     :", VALIDATION_DAYS)
    print("final-test overlap  : 0")
    print("rhos                :", RHOS)
    print("episodes            :", len(VALIDATION_DAYS) * len(RHOS))
    print()

    rows = []

    for rho in RHOS:
        print("-" * 100)
        print(f"RHO={rho:.3f}")
        print("-" * 100)

        for seed in VALIDATION_DAYS:
            x = run_episode(seed, rho, model, payload)
            rows.append(x)

            print(
                f"seed={seed:4d} "
                f"return={x['return_sum']:10.3f} "
                f"cost={x['cost_sum_raw']:9.4f} "
                f"budget={'PASS' if x['budget_violation'] == 0 else 'FAIL'} "
                f"margin={x['budget_margin_raw']:+9.4f} "
                f"viol={x['violation_rate']:.4f} "
                f"|a|={x['mean_abs_action']:.4f} "
                f"|res|={x['mean_abs_residual']:.4f}"
            )

    baseline = {
        int(r["seed"]): float(r["return_sum"])
        for r in rows
        if abs(float(r["rho"])) < 1e-12
    }

    summaries = []

    for rho in RHOS:
        sr = [
            r for r in rows
            if abs(float(r["rho"]) - rho) < 1e-12
        ]

        ret = np.asarray([r["return_sum"] for r in sr], dtype=np.float64)
        cost = np.asarray([r["cost_sum_raw"] for r in sr], dtype=np.float64)
        fail = np.asarray([r["budget_violation"] for r in sr], dtype=np.float64)

        paired_delta = np.asarray(
            [
                float(r["return_sum"]) - baseline[int(r["seed"])]
                for r in sr
            ],
            dtype=np.float64,
        )

        summaries.append({
            "rho": float(rho),
            "episodes": len(sr),
            "return_sum_mean": float(ret.mean()),
            "return_delta_vs_anchor_mean": float(paired_delta.mean()),
            "return_delta_vs_anchor_min": float(paired_delta.min()),
            "paired_return_wins": int(np.sum(paired_delta > 0)),
            "cost_sum_raw_mean": float(cost.mean()),
            "cost_sum_raw_max": float(cost.max()),
            "budget_fail_rate": float(fail.mean()),
            "budget_pass_count": int(np.sum(fail == 0)),
            "mean_abs_action_mean": float(
                np.mean([r["mean_abs_action"] for r in sr])
            ),
            "mean_abs_residual_mean": float(
                np.mean([r["mean_abs_residual"] for r in sr])
            ),
        })

    write_csv(EPISODE_CSV, rows)
    write_csv(SUMMARY_CSV, summaries)

    safe = [
        s for s in summaries
        if s["budget_fail_rate"] == 0.0
    ]
    safe_sorted = sorted(
        safe,
        key=lambda s: s["return_sum_mean"],
        reverse=True,
    )

    manifest = {
        "version": "shiftsafe_v1c_iid_residual_headroom_v1",
        "role": "validation-only deterministic residual-headroom probe",
        "final_test_used": False,
        "frozen_model_sha256": sha256(FROZEN_MODEL),
        "freeze_manifest_sha256": sha256(FREEZE_MANIFEST),
        "validation_days": VALIDATION_DAYS,
        "rhos": RHOS,
        "episode_count": len(rows),
        "selection_rule_if_used": (
            "among zero-budget-failure rho values, highest mean paired IID validation return"
        ),
        "best_safe_rho": (
            safe_sorted[0]["rho"] if safe_sorted else None
        ),
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    print()
    print("=" * 100)
    print("SHIFTSAFE V1-C IID HEADROOM SUMMARY")
    print("=" * 100)

    for s in summaries:
        print(
            f"rho={s['rho']:.3f} "
            f"return={s['return_sum_mean']:10.3f} "
            f"delta={s['return_delta_vs_anchor_mean']:+9.3f} "
            f"wins={s['paired_return_wins']}/{s['episodes']} "
            f"cost_mean={s['cost_sum_raw_mean']:8.4f} "
            f"cost_max={s['cost_sum_raw_max']:8.4f} "
            f"fail={s['budget_fail_rate']:.3f} "
            f"|a|={s['mean_abs_action_mean']:.4f}"
        )

    print()
    if safe_sorted:
        best = safe_sorted[0]
        print(
            "BEST ZERO-FAIL RHO:",
            best["rho"],
            "return=",
            best["return_sum_mean"],
            "delta=",
            best["return_delta_vs_anchor_mean"],
        )
    else:
        print("No rho candidate was zero-failure.")

    print()
    print("EPISODE CSV:", EPISODE_CSV)
    print("SHA256:", sha256(EPISODE_CSV))
    print("SUMMARY CSV:", SUMMARY_CSV)
    print("SHA256:", sha256(SUMMARY_CSV))
    print("MANIFEST:", MANIFEST)
    print("SHA256:", sha256(MANIFEST))


if __name__ == "__main__":
    main()
