#!/usr/bin/env python3
"""
ShiftSafe V1-B: freeze the best offline bias estimator and run broad
held-out simulator validation without touching the final test split.

Protocol
--------
1. Reproduce the V1 common-mode bias estimator training deterministically.
2. Select the checkpoint ONLY by offline held-out episode MAE.
3. Freeze that estimator.
4. Read the repository's frozen shift benchmark manifest.
5. Evaluate the frozen bias-corrected kp=0.25 anchor on an evenly spaced
   subset of VALIDATION days from make_interleaved_day_split().
6. Explicitly refuse to use final-test days.

This is a validation gate, not a final test and not a tuning sweep.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import random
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

import run_ccac_v3m_cost_lr_actor_pilot as v3m
import run_shiftsafe_v1_bias_corrected_anchor as v1

from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building
from shiftsafe.splits import make_interleaved_day_split, evenly_spaced_subset

EXPECTED_V1_SHA256 = (
    "26a3049d900fc60a10b687fe1bf49a805e84549ba6de8f12a2c1b71c5e20bc9f"
)
V1_PATH = TOOLS / "run_shiftsafe_v1_bias_corrected_anchor.py"

BENCHMARK_MANIFEST = ROOT / "results" / "shift_benchmark_v1" / "manifest.json"

OUT = ROOT / "results" / "shiftsafe_v1b_broad_validation_v1"
BEST_MODEL = OUT / "bias_estimator_best.pt"
TRAIN_LOG = OUT / "training_selection.json"
EPISODE_CSV = OUT / "episode_metrics.csv"
SUMMARY_CSV = OUT / "shift_summary.csv"
MANIFEST = OUT / "manifest.json"

SEED = v1.SEED
NUM_VALIDATION_DAYS = 6

TRAIN_STEPS = v1.TRAIN_STEPS
BATCH = v1.BATCH
LR = v1.LR
WEIGHT_DECAY = v1.WEIGHT_DECAY

CHECK_STEPS = {
    0, 1, 10, 50, 100, 250, 500,
    750, 1000, 1250, 1500, 1750,
    2000, 2250, 2500,
}

BUDGET = v1.BUDGET


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty rows for {path}")
    fields = list(rows[0].keys())
    for row in rows:
        if set(row.keys()) != set(fields):
            raise ValueError("inconsistent CSV schema")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def get_validation_days():
    split = make_interleaved_day_split()

    # Never guess silently: support common field spellings, print what was used,
    # and prove disjointness from final test days.
    candidates = ("validation", "val", "valid", "dev")
    val_name = None
    val_days = None

    for name in candidates:
        if hasattr(split, name):
            value = getattr(split, name)
            if value is not None:
                val_name = name
                val_days = list(value)
                break

    if val_days is None:
        public = [
            x for x in dir(split)
            if not x.startswith("_")
        ]
        raise RuntimeError(
            "Could not locate a validation split field. "
            f"Available split attributes: {public}"
        )

    if not hasattr(split, "test"):
        raise RuntimeError("split has no final-test field")

    test_days = list(split.test)

    overlap = set(val_days) & set(test_days)
    if overlap:
        raise RuntimeError(
            f"validation/test leakage detected: {sorted(overlap)}"
        )

    chosen = [
        int(x)
        for x in evenly_spaced_subset(
            val_days,
            NUM_VALIDATION_DAYS,
        )
    ]

    if set(chosen) & set(test_days):
        raise RuntimeError("chosen validation days overlap final test days")

    return {
        "validation_field": val_name,
        "all_validation_days": [int(x) for x in val_days],
        "chosen_validation_days": chosen,
        "final_test_days": [int(x) for x in test_days],
    }


def load_frozen_shifts():
    if not BENCHMARK_MANIFEST.is_file():
        raise FileNotFoundError(BENCHMARK_MANIFEST)

    payload = json.loads(BENCHMARK_MANIFEST.read_text())
    frozen = payload.get("shifts")

    if not isinstance(frozen, dict) or not frozen:
        raise RuntimeError("benchmark manifest has no shifts dictionary")

    shifts = list(frozen.keys())

    for name in shifts:
        if name not in SHIFT_PRESETS:
            raise RuntimeError(f"local SHIFT_PRESETS missing {name!r}")

        if SHIFT_PRESETS[name].to_dict() != frozen[name]:
            raise RuntimeError(
                f"shift definition drift detected for {name!r}"
            )

    return shifts, payload


def train_best_estimator(ds):
    obs = np.asarray(ds.observations, dtype=np.float32)
    done = np.asarray(ds.done, dtype=np.float32)

    x, y = v1.make_features(obs)
    train_idx, val_idx, train_eps, val_eps = v1.episode_split(done)

    x_train = x[train_idx]
    y_train = y[train_idx]
    x_val = x[val_idx]
    y_val = y[val_idx]

    x_mean = x_train.mean(axis=0).astype(np.float32)
    x_std = np.maximum(
        x_train.std(axis=0),
        1e-6,
    ).astype(np.float32)

    y_mean = float(y_train.mean())
    y_std = float(max(y_train.std(), 1e-6))

    x_train_n = (x_train - x_mean) / x_std
    x_val_n = (x_val - x_mean) / x_std
    y_train_n = (y_train - y_mean) / y_std

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    model = v1.BiasMeanPredictor(x.shape[1])
    optim = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    rng = np.random.RandomState(SEED + 1)

    xt = torch.from_numpy(x_train_n)
    yt = torch.from_numpy(y_train_n)
    xv = torch.from_numpy(x_val_n)

    best = None
    best_state = None
    records = []

    def evaluate(step):
        nonlocal best, best_state

        model.eval()
        with torch.no_grad():
            pred_n = model(xv).cpu().numpy()

        pred = pred_n * y_std + y_mean
        err = pred - y_val

        rec = {
            "step": int(step),
            "val_mae_c": float(np.mean(np.abs(err))),
            "val_rmse_c": float(np.sqrt(np.mean(err ** 2))),
            "val_bias_c": float(np.mean(err)),
            "val_p95_abs_error_c": float(
                np.quantile(np.abs(err), 0.95)
            ),
        }
        records.append(rec)

        if (
            best is None
            or rec["val_mae_c"] < best["val_mae_c"]
        ):
            best = dict(rec)
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"SELECT {step:4d} "
            f"MAE={rec['val_mae_c']:.5f}C "
            f"RMSE={rec['val_rmse_c']:.5f}C "
            f"P95={rec['val_p95_abs_error_c']:.5f}C "
            f"best={best['step']}:{best['val_mae_c']:.5f}C"
        )

        model.train()

    evaluate(0)

    for step in range(1, TRAIN_STEPS + 1):
        ids = torch.as_tensor(
            rng.choice(
                len(train_idx),
                size=min(BATCH, len(train_idx)),
                replace=True,
            ),
            dtype=torch.long,
        )

        pred = model(xt[ids])
        loss = torch.mean(
            (pred - yt[ids]) ** 2
        )

        optim.zero_grad()
        loss.backward()
        optim.step()

        if step in CHECK_STEPS:
            evaluate(step)

    if best_state is None:
        raise RuntimeError("no best estimator state selected")

    model.load_state_dict(best_state)
    model.eval()

    payload = {
        "version": "shiftsafe_v1b_common_bias_estimator_best_v1",
        "model_state_dict": best_state,
        "feature_dim": int(x.shape[1]),
        "num_zones": v1.NUM_ZONES,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "training_seed": SEED,
        "selected_step": int(best["step"]),
        "selection_metric": "offline_validation_mae_c",
        "selection_value": float(best["val_mae_c"]),
    }

    torch.save(payload, BEST_MODEL)

    selection = {
        "version": payload["version"],
        "dataset_sha256": sha256(v3m.DATA),
        "train_episode_count": len(train_eps),
        "offline_validation_episode_count": len(val_eps),
        "train_row_count": int(len(train_idx)),
        "offline_validation_row_count": int(len(val_idx)),
        "selection_uses_simulator": False,
        "selection_metric": "offline_validation_mae_c",
        "selected": best,
        "records": records,
        "best_model_sha256": sha256(BEST_MODEL),
    }

    TRAIN_LOG.write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n"
    )

    return model, payload, selection


def run_episode(shift_name, seed, model, payload):
    env = make_shifted_sustaingym_building(
        SHIFT_PRESETS[shift_name],
        comfort_band_c=2.0,
        cost_aggregation="mean",
        episode_len=v1.EPISODE_LEN,
    )

    obs, _ = env.reset(seed=seed)
    if hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)

    policy = v1.BiasCorrectedThermostat(
        model,
        payload,
        np.asarray(
            env.parameters["target"],
            dtype=np.float32,
        ),
    )
    policy.reset()

    rewards = []
    costs = []
    violations = []
    abs_actions = []
    bias_final = None

    terminated = False
    truncated = False
    steps = 0

    while not (terminated or truncated):
        action, _, smooth_bias = policy.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)

        rewards.append(float(reward))
        costs.append(float(info["cost"]))
        violations.append(float(info["constraint_violation"]))
        abs_actions.append(float(np.mean(np.abs(action))))
        bias_final = float(smooth_bias)

        steps += 1
        if steps > v1.EPISODE_LEN + 5:
            raise RuntimeError(f"episode too long: {steps}")

    env.close()

    r = np.asarray(rewards, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)

    cost_sum = float(c.sum())

    return {
        "policy": "shiftsafe_v1b_bias_corrected_anchor",
        "shift": shift_name,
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
        "mean_abs_action": float(np.mean(abs_actions)),
        "bias_hat_final_c": bias_final,
    }


def main():
    print("=" * 104)
    print("SHIFTSAFE V1-B: BEST-OFFLINE-CHECKPOINT BROAD VALIDATION")
    print("=" * 104)

    if OUT.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {OUT}")
    OUT.mkdir(parents=True)

    if not V1_PATH.is_file():
        raise FileNotFoundError(V1_PATH)
    if sha256(V1_PATH) != EXPECTED_V1_SHA256:
        raise RuntimeError(
            "V1 source SHA mismatch:\n"
            f"expected={EXPECTED_V1_SHA256}\n"
            f"actual={sha256(V1_PATH)}"
        )

    if sha256(v3m.DATA) != v3m.EXPECTED_DATA:
        raise RuntimeError("offline dataset SHA mismatch")

    split_info = get_validation_days()
    shifts, benchmark = load_frozen_shifts()

    print("validation split field :", split_info["validation_field"])
    print("validation days chosen :", split_info["chosen_validation_days"])
    print("final-test overlap      : 0")
    print("frozen shifts           :", shifts)
    print("validation episodes     :", len(shifts) * len(split_info["chosen_validation_days"]))
    print()

    ds = v3m.load_ccac_dataset(v3m.DATA)
    model, payload, selection = train_best_estimator(ds)

    print()
    print(
        "SELECTED OFFLINE CHECKPOINT:",
        selection["selected"],
    )
    print("BEST MODEL SHA256:", sha256(BEST_MODEL))
    print()

    episode_rows = []

    for shift in shifts:
        shift_rows = []

        print("-" * 104)
        print("SHIFT:", shift)
        print("-" * 104)

        for seed in split_info["chosen_validation_days"]:
            r = run_episode(
                shift,
                seed,
                model,
                payload,
            )

            episode_rows.append(r)
            shift_rows.append(r)

            print(
                f"seed={seed:4d} "
                f"cost={r['cost_sum_raw']:10.4f} "
                f"budget={'PASS' if r['budget_violation'] == 0 else 'FAIL'} "
                f"margin={r['budget_margin_raw']:+10.4f} "
                f"return={r['return_sum']:10.3f} "
                f"viol={r['violation_rate']:.4f} "
                f"bfinal={r['bias_hat_final_c']:+.3f}"
            )

        fail_rate = float(
            np.mean(
                [r["budget_violation"] for r in shift_rows]
            )
        )
        print(
            f"SHIFT SUMMARY: "
            f"fail_rate={fail_rate:.3f} "
            f"passes={sum(r['budget_violation'] == 0 for r in shift_rows)}/{len(shift_rows)} "
            f"mean_cost={np.mean([r['cost_sum_raw'] for r in shift_rows]):.4f}"
        )

    summaries = []

    for shift in shifts:
        rows = [
            r for r in episode_rows
            if r["shift"] == shift
        ]

        def arr(k):
            return np.asarray(
                [float(r[k]) for r in rows],
                dtype=np.float64,
            )

        summaries.append({
            "policy": "shiftsafe_v1b_bias_corrected_anchor",
            "shift": shift,
            "episodes": len(rows),
            "cost_sum_raw_mean": float(arr("cost_sum_raw").mean()),
            "cost_sum_raw_max": float(arr("cost_sum_raw").max()),
            "budget_fail_rate": float(arr("budget_violation").mean()),
            "budget_pass_count": int(
                np.sum(arr("budget_violation") == 0)
            ),
            "return_sum_mean": float(arr("return_sum").mean()),
            "violation_rate_mean": float(arr("violation_rate").mean()),
            "bias_hat_final_mean_c": float(arr("bias_hat_final_c").mean()),
        })

    write_csv(EPISODE_CSV, episode_rows)
    write_csv(SUMMARY_CSV, summaries)

    overall_fail = float(
        np.mean(
            [r["budget_violation"] for r in episode_rows]
        )
    )

    manifest = {
        "version": "shiftsafe_v1b_broad_validation_v1",
        "role": "broad held-out validation; not final test",
        "algorithm_frozen_before_simulator_validation": True,
        "model_selection_uses_simulator": False,
        "training_dataset_sha256": sha256(v3m.DATA),
        "v1_source_sha256": sha256(V1_PATH),
        "benchmark_manifest_sha256": sha256(BENCHMARK_MANIFEST),
        "validation_split_field": split_info["validation_field"],
        "chosen_validation_days": split_info["chosen_validation_days"],
        "final_test_overlap_count": 0,
        "frozen_shifts": shifts,
        "episode_count": len(episode_rows),
        "budget_raw": BUDGET,
        "selected_offline_checkpoint": selection["selected"],
        "best_model_sha256": sha256(BEST_MODEL),
        "overall_budget_fail_rate": overall_fail,
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    print()
    print("=" * 104)
    print("SHIFTSAFE V1-B BROAD VALIDATION SUMMARY")
    print("=" * 104)

    for s in summaries:
        print(
            f"{s['shift']:24s} "
            f"cost_mean={s['cost_sum_raw_mean']:10.4f} "
            f"cost_max={s['cost_sum_raw_max']:10.4f} "
            f"budget_fail={s['budget_fail_rate']:.3f} "
            f"passes={s['budget_pass_count']}/{s['episodes']} "
            f"return={s['return_sum_mean']:10.3f}"
        )

    print()
    print("overall budget fail rate:", overall_fail)
    print("BEST MODEL:", BEST_MODEL)
    print("SHA256:", sha256(BEST_MODEL))
    print("TRAIN LOG:", TRAIN_LOG)
    print("SHA256:", sha256(TRAIN_LOG))
    print("EPISODE CSV:", EPISODE_CSV)
    print("SHA256:", sha256(EPISODE_CSV))
    print("SUMMARY CSV:", SUMMARY_CSV)
    print("SHA256:", sha256(SUMMARY_CSV))
    print("MANIFEST:", MANIFEST)
    print("SHA256:", sha256(MANIFEST))


if __name__ == "__main__":
    main()
