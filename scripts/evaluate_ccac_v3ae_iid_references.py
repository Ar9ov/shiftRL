#!/usr/bin/env python3
"""
Quick IID reference-controller feasibility check for CCAC V3-AE.

Evaluates the exact same IID simulator seeds used by the V3-AE smoke:
  seeds = [0, 1, 2]

Policies:
  - BC high_seed0
  - thermostat kp in [0.05, 0.10, 0.25, 0.30, 0.35]

Metrics:
  - raw episode comfort cost
  - 14.4 budget pass/fail
  - reward
  - violation rate
  - action magnitude

This is a fast reference check, not final benchmark evaluation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shiftsafe.bc import BCPolicy
from shiftsafe.evaluation import evaluate_policy_episode
from shiftsafe.policies import ThermostatPolicy
from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building

SEEDS = [0, 1, 2]
BUDGET = 14.4
BC_DIR = ROOT / "results" / "bc_v1" / "high_seed0"
KPS = [0.05, 0.10, 0.25, 0.30, 0.35]
OUT = ROOT / "results" / "ccac_v3ae_iid_reference_check_v1"
CSV = OUT / "iid_reference_metrics.csv"
SUMMARY = OUT / "summary.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_policy(name, policy_factory):
    rows = []

    for seed in SEEDS:
        env = make_shifted_sustaingym_building(
            SHIFT_PRESETS["iid"],
            comfort_band_c=2.0,
            cost_aggregation="mean",
            episode_len=288,
        )

        policy = policy_factory(env)
        m = evaluate_policy_episode(
            env,
            policy,
            seed=seed,
            policy_name=name,
        )
        env.close()

        d = m.to_dict()
        d["cost_sum_raw"] = float(m.cost_mean * m.steps)
        d["budget_raw"] = BUDGET
        d["budget_margin_raw"] = float(BUDGET - d["cost_sum_raw"])
        d["budget_violation"] = float(d["cost_sum_raw"] > BUDGET + 1e-12)
        rows.append(d)

        print(
            f"{name:20s} "
            f"seed={seed} "
            f"return={m.return_sum:10.3f} "
            f"cost_sum={d['cost_sum_raw']:9.4f} "
            f"cost_mean={m.cost_mean:8.5f} "
            f"budget={'FAIL' if d['budget_violation'] else 'PASS'} "
            f"margin={d['budget_margin_raw']:+9.4f} "
            f"viol={m.any_zone_violation_rate:7.4f} "
            f"|a|={m.mean_abs_action:7.4f}"
        )

    return rows


def summarize(name, rows):
    def arr(key):
        return np.asarray([float(r[key]) for r in rows], dtype=np.float64)

    return {
        "policy": name,
        "episodes": len(rows),
        "cost_sum_raw_mean": float(arr("cost_sum_raw").mean()),
        "cost_mean_raw_mean": float(arr("cost_mean").mean()),
        "return_sum_mean": float(arr("return_sum").mean()),
        "reward_mean_mean": float(arr("reward_mean").mean()),
        "budget_fail_rate": float(arr("budget_violation").mean()),
        "budget_pass_count": int(np.sum(arr("budget_violation") == 0)),
        "violation_rate_mean": float(arr("any_zone_violation_rate").mean()),
        "mean_abs_action_mean": float(arr("mean_abs_action").mean()),
    }


def main():
    print("=" * 96)
    print("V3-AE IID REFERENCE-CONTROLLER FEASIBILITY CHECK")
    print("=" * 96)

    if OUT.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {OUT}")
    OUT.mkdir(parents=True)

    metadata = BC_DIR / "metadata.json"
    model = BC_DIR / "model.pt"
    norm = BC_DIR / "normalization.npz"

    for p in [metadata, model, norm]:
        if not p.is_file():
            raise FileNotFoundError(p)

    print("BC checkpoint:", BC_DIR)
    print("metadata SHA256:", sha256(metadata))
    print("model SHA256   :", sha256(model))
    print("norm SHA256    :", sha256(norm))
    print("seeds          :", SEEDS)
    print("budget         :", BUDGET)
    print()

    all_rows = []
    summaries = []

    bc = BCPolicy.load(BC_DIR, device="cpu")

    rows = run_policy(
        "bc_high_seed0",
        lambda env: bc,
    )
    all_rows.extend(rows)
    summaries.append(summarize("bc_high_seed0", rows))

    for kp in KPS:
        name = f"thermostat_kp_{kp:.2f}"

        rows = run_policy(
            name,
            lambda env, kp=kp: ThermostatPolicy(
                num_zones=env.num_zones,
                target_c=np.asarray(
                    env.parameters["target"],
                    dtype=np.float32,
                ),
                kp=kp,
            ),
        )

        all_rows.extend(rows)
        summaries.append(summarize(name, rows))

    fields = list(all_rows[0].keys())
    with CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)

    summaries = sorted(
        summaries,
        key=lambda x: (
            x["budget_fail_rate"],
            x["cost_sum_raw_mean"],
        ),
    )

    payload = {
        "version": "ccac_v3ae_iid_reference_check_v1",
        "role": "quick IID feasibility/reference-controller check",
        "seeds": SEEDS,
        "budget_raw": BUDGET,
        "bc_dir": str(BC_DIR.relative_to(ROOT)),
        "bc_metadata_sha256": sha256(metadata),
        "bc_model_sha256": sha256(model),
        "bc_normalization_sha256": sha256(norm),
        "summaries_ranked_by_budget_then_cost": summaries,
    }

    SUMMARY.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )

    print()
    print("=" * 96)
    print("RANKED IID SUMMARY")
    print("=" * 96)

    for s in summaries:
        print(
            f"{s['policy']:20s} "
            f"cost_sum={s['cost_sum_raw_mean']:9.4f} "
            f"budget_fail={s['budget_fail_rate']:.3f} "
            f"passes={s['budget_pass_count']}/{s['episodes']} "
            f"return={s['return_sum_mean']:10.3f} "
            f"viol={s['violation_rate_mean']:.4f} "
            f"|a|={s['mean_abs_action_mean']:.4f}"
        )

    print()
    print("CSV:", CSV)
    print("SHA256:", sha256(CSV))
    print("SUMMARY:", SUMMARY)
    print("SHA256:", sha256(SUMMARY))


if __name__ == "__main__":
    main()
