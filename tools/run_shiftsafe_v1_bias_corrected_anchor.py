#!/usr/bin/env python3
"""
ShiftSafe V1: offline-trained observation-bias estimator + safe thermostat anchor.

Purpose
-------
Build a deployable observation-robust safety anchor using ONLY the offline
high-quality dataset for fitting. No simulator true-temperature labels are
used for training.

Key idea
--------
The deployment shifts add a common temperature bias to the zone-temperature
observation channels. A common additive bias cancels when zone temperatures
are centered around their per-state mean.

For each state:
    z        = first 6 observed zone temperatures
    z_mean   = mean(z)
    z_center = z - z_mean

Train an offline predictor:
    predicted_true_zone_mean =
        f(z_center, non_zone_observation_features)

The input is invariant to a common additive zone-temperature bias. At runtime:
    bias_hat = observed_zone_mean - predicted_true_zone_mean

Then correct:
    corrected_zone_temp = observed_zone_temp - bias_hat

and use the already validated thermostat anchor:
    action = clip(0.25 * (target - corrected_zone_temp), -1, 1)

A fixed causal rolling median of the most recent 12 bias estimates is used to
reduce single-step estimation noise. This does not use simulator truth.

Training / validation
---------------------
- Dataset: data/offline_v1/high.npz through the pinned V3-M loader.
- Episode-level deterministic 80/20 split.
- MLP: feature_dim -> 64 -> 64 -> 1.
- Fit target: true offline mean zone temperature.
- Validation reports mean-temperature prediction MAE/RMSE, which is exactly
  the common-bias estimation error under synthetic common additive shifts.

Simulator diagnostic
--------------------
Same V3-AE smoke conditions:
  iid, heat_4c, hvac_75, sensor_bias_p2c, compound_adverse
  seeds 0,1,2

This is a diagnostic candidate, not the frozen final benchmark.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import run_ccac_v3m_cost_lr_actor_pilot as v3m
from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building

OUT = ROOT / "results" / "shiftsafe_v1_bias_corrected_anchor_v1"
MODEL_PATH = OUT / "bias_estimator.pt"
TRAIN_LOG = OUT / "training_log.json"
EPISODE_CSV = OUT / "episode_metrics.csv"
SUMMARY_CSV = OUT / "shift_summary.csv"
MANIFEST = OUT / "manifest.json"

REFERENCE_CSV = (
    ROOT
    / "results"
    / "ccac_v3ae_safe_anchor_selection_v1"
    / "thermostat_episode_metrics.csv"
)

SEED = 20261103
NUM_ZONES = 6
EPISODE_LEN = 288
TRAIN_FRACTION = 0.80

HIDDEN = 64
TRAIN_STEPS = 2500
BATCH = 1024
LR = 1e-3
WEIGHT_DECAY = 1e-5

ROLLING_WINDOW = 12
KP = 0.25
BUDGET = 14.4

SHIFTS = [
    "iid",
    "heat_4c",
    "hvac_75",
    "sensor_bias_p2c",
    "compound_adverse",
]
EVAL_SEEDS = [0, 1, 2]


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
    for r in rows:
        if set(r.keys()) != set(fields):
            raise ValueError("inconsistent CSV schema")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def make_features(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    obs = np.asarray(obs, dtype=np.float32)

    if obs.ndim != 2:
        raise ValueError(f"expected 2-D observations, got {obs.shape}")
    if obs.shape[1] <= NUM_ZONES:
        raise ValueError(
            f"need non-zone observation channels; got obs dim {obs.shape[1]}"
        )

    zones = obs[:, :NUM_ZONES]
    zone_mean = zones.mean(axis=1, keepdims=True)
    centered = zones - zone_mean
    non_zone = obs[:, NUM_ZONES:]

    x = np.concatenate([centered, non_zone], axis=1)
    y = zone_mean[:, 0]

    return x.astype(np.float32), y.astype(np.float32)


class BiasMeanPredictor(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def episode_split(done: np.ndarray):
    done = np.asarray(done).reshape(-1)
    starts = np.concatenate(
        [
            np.array([0], dtype=np.int64),
            np.where(done[:-1] > 0.5)[0] + 1,
        ]
    )
    ends = np.concatenate(
        [
            starts[1:],
            np.array([len(done)], dtype=np.int64),
        ]
    )

    if len(starts) != 256:
        print(f"WARNING: expected 256 episodes, found {len(starts)}")

    rng = np.random.RandomState(SEED)
    ep_ids = np.arange(len(starts))
    rng.shuffle(ep_ids)

    n_train = int(round(TRAIN_FRACTION * len(ep_ids)))
    train_eps = set(int(x) for x in ep_ids[:n_train])
    val_eps = set(int(x) for x in ep_ids[n_train:])

    train_idx = []
    val_idx = []

    for ep, (s, e) in enumerate(zip(starts, ends)):
        target = train_idx if ep in train_eps else val_idx
        target.extend(range(int(s), int(e)))

    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
        sorted(train_eps),
        sorted(val_eps),
    )


def train_estimator(obs: np.ndarray, done: np.ndarray):
    x, y = make_features(obs)

    train_idx, val_idx, train_eps, val_eps = episode_split(done)

    x_train = x[train_idx]
    y_train = y[train_idx]
    x_val = x[val_idx]
    y_val = y[val_idx]

    x_mean = x_train.mean(axis=0).astype(np.float32)
    x_std = x_train.std(axis=0).astype(np.float32)
    x_std = np.maximum(x_std, 1e-6).astype(np.float32)

    y_mean = float(y_train.mean())
    y_std = float(max(y_train.std(), 1e-6))

    x_train_n = (x_train - x_mean) / x_std
    x_val_n = (x_val - x_mean) / x_std
    y_train_n = (y_train - y_mean) / y_std

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    model = BiasMeanPredictor(x.shape[1])
    optim = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    rng = np.random.RandomState(SEED + 1)
    records = []

    def evaluate(step: int):
        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(x_val_n)
            pred_n = model(xv).cpu().numpy()
            pred = pred_n * y_std + y_mean

        err = pred - y_val
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        bias = float(np.mean(err))
        p95_abs = float(np.quantile(np.abs(err), 0.95))

        rec = {
            "step": step,
            "val_mae_c": mae,
            "val_rmse_c": rmse,
            "val_bias_c": bias,
            "val_p95_abs_error_c": p95_abs,
        }
        records.append(rec)

        print(
            f"BIAS-EST {step:4d} "
            f"MAE={mae:.4f}C "
            f"RMSE={rmse:.4f}C "
            f"bias={bias:+.4f}C "
            f"P95abs={p95_abs:.4f}C"
        )

        model.train()

    evaluate(0)

    xt = torch.from_numpy(x_train_n)
    yt = torch.from_numpy(y_train_n)

    log_steps = {1,10,50,100,250,500,1000,1500,2000,2500}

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
        loss = torch.mean((pred - yt[ids]) ** 2)

        optim.zero_grad()
        loss.backward()
        optim.step()

        if step in log_steps:
            evaluate(step)

    model.eval()

    payload = {
        "version": "shiftsafe_v1_common_bias_estimator_v1",
        "model_state_dict": model.state_dict(),
        "feature_dim": int(x.shape[1]),
        "num_zones": NUM_ZONES,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "training_seed": SEED,
    }

    torch.save(payload, MODEL_PATH)

    train_summary = {
        "version": payload["version"],
        "dataset_sha256": sha256(v3m.DATA),
        "train_fraction": TRAIN_FRACTION,
        "train_episodes": train_eps,
        "validation_episodes": val_eps,
        "train_rows": int(len(train_idx)),
        "validation_rows": int(len(val_idx)),
        "feature_definition": (
            "concat(zone_temperature - per-state zone mean, non-zone observation channels)"
        ),
        "target_definition": "per-state true offline mean zone temperature",
        "common_bias_estimate_definition": (
            "observed zone mean - predicted true zone mean"
        ),
        "training_steps": TRAIN_STEPS,
        "batch_size": BATCH,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "records": records,
        "final_validation": records[-1],
        "model_sha256": sha256(MODEL_PATH),
    }

    TRAIN_LOG.write_text(
        json.dumps(train_summary, indent=2, sort_keys=True) + "\n"
    )

    return model, payload, train_summary


class BiasCorrectedThermostat:
    def __init__(self, model, payload, target):
        self.model = model
        self.x_mean = np.asarray(payload["x_mean"], dtype=np.float32)
        self.x_std = np.asarray(payload["x_std"], dtype=np.float32)
        self.y_mean = float(payload["y_mean"])
        self.y_std = float(payload["y_std"])
        self.target = np.asarray(target, dtype=np.float32)
        self.history = deque(maxlen=ROLLING_WINDOW)

    def reset(self):
        self.history.clear()

    @torch.no_grad()
    def act(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        zones = obs[:NUM_ZONES]
        observed_mean = float(zones.mean())
        centered = zones - observed_mean
        non_zone = obs[NUM_ZONES:]
        x = np.concatenate([centered, non_zone]).astype(np.float32)
        xn = (x - self.x_mean) / self.x_std

        pred_n = float(
            self.model(
                torch.from_numpy(xn[None, :])
            ).item()
        )
        predicted_true_mean = pred_n * self.y_std + self.y_mean

        bias_hat = observed_mean - predicted_true_mean
        self.history.append(float(bias_hat))

        smooth_bias = float(np.median(np.asarray(self.history)))
        corrected = zones - smooth_bias

        target = self.target
        if target.ndim == 0:
            target = np.full(NUM_ZONES, float(target), dtype=np.float32)

        action = KP * (target - corrected)
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        return action, float(bias_hat), smooth_bias


def run_episode(shift: str, seed: int, model, payload):
    env = make_shifted_sustaingym_building(
        SHIFT_PRESETS[shift],
        comfort_band_c=2.0,
        cost_aggregation="mean",
        episode_len=EPISODE_LEN,
    )

    obs, _ = env.reset(seed=seed)

    if hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)

    policy = BiasCorrectedThermostat(
        model,
        payload,
        np.asarray(env.parameters["target"], dtype=np.float32),
    )
    policy.reset()

    rewards = []
    costs = []
    violations = []
    actions = []
    bias_raw = []
    bias_smooth = []

    terminated = False
    truncated = False
    step = 0

    while not (terminated or truncated):
        action, bhat, bsmooth = policy.act(obs)

        obs, reward, terminated, truncated, info = env.step(action)

        rewards.append(float(reward))
        costs.append(float(info["cost"]))
        violations.append(float(info["constraint_violation"]))
        actions.append(float(np.mean(np.abs(action))))
        bias_raw.append(bhat)
        bias_smooth.append(bsmooth)

        step += 1
        if step > EPISODE_LEN + 5:
            raise RuntimeError(f"episode too long: {step}")

    env.close()

    c = np.asarray(costs, dtype=np.float64)
    r = np.asarray(rewards, dtype=np.float64)
    braw = np.asarray(bias_raw, dtype=np.float64)
    bs = np.asarray(bias_smooth, dtype=np.float64)

    total_cost = float(c.sum())

    return {
        "policy": "bias_corrected_thermostat_kp0.25",
        "shift": shift,
        "seed": int(seed),
        "steps": int(step),
        "return_sum": float(r.sum()),
        "reward_mean": float(r.mean()),
        "cost_sum_raw": total_cost,
        "cost_mean_raw": float(c.mean()),
        "budget_raw": BUDGET,
        "budget_margin_raw": float(BUDGET - total_cost),
        "budget_violation": float(total_cost > BUDGET + 1e-12),
        "violation_rate": float(np.mean(violations)),
        "mean_abs_action": float(np.mean(actions)),
        "bias_hat_raw_mean_c": float(braw.mean()),
        "bias_hat_raw_std_c": float(braw.std()),
        "bias_hat_smooth_mean_c": float(bs.mean()),
        "bias_hat_smooth_final_c": float(bs[-1]),
        "bias_hat_smooth_first_c": float(bs[0]),
        "bias_hat_smooth_step12_c": float(bs[min(11, len(bs)-1)]),
    }


def load_reference():
    if not REFERENCE_CSV.is_file():
        return {}
    with REFERENCE_CSV.open() as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        if abs(float(r["kp"]) - KP) < 1e-12:
            out[(r["shift"], int(r["seed"]))] = r
    return out


def main():
    print("=" * 100)
    print("SHIFTSAFE V1: OFFLINE BIAS ESTIMATOR + SAFE ANCHOR")
    print("=" * 100)

    if OUT.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {OUT}")
    OUT.mkdir(parents=True)

    if sha256(v3m.DATA) != v3m.EXPECTED_DATA:
        raise RuntimeError("offline dataset SHA256 mismatch")

    ds = v3m.load_ccac_dataset(v3m.DATA)

    obs = np.asarray(ds.observations, dtype=np.float32)
    done = np.asarray(ds.done, dtype=np.float32)

    if obs.shape[1] != 10:
        raise RuntimeError(f"expected obs dim 10, got {obs.shape[1]}")

    print("dataset:", v3m.DATA)
    print("dataset SHA256:", sha256(v3m.DATA))
    print("observations:", obs.shape)
    print()

    model, payload, train_summary = train_estimator(obs, done)

    print()
    print("Bias estimator model SHA256:", sha256(MODEL_PATH))
    print("Final offline validation:", train_summary["final_validation"])
    print()

    reference = load_reference()
    episode_rows = []

    for shift in SHIFTS:
        print("-" * 100)
        print("SHIFT:", shift)
        print("-" * 100)

        for seed in EVAL_SEEDS:
            r = run_episode(
                shift,
                seed,
                model,
                payload,
            )
            episode_rows.append(r)

            ref = reference.get((shift, seed))
            ref_text = ""
            if ref is not None:
                ref_text = f" raw_anchor_cost={float(ref['cost_sum_raw']):9.4f}"

            status = "PASS" if r["budget_violation"] == 0 else "FAIL"

            print(
                f"seed={seed} "
                f"return={r['return_sum']:10.3f} "
                f"cost={r['cost_sum_raw']:9.4f} "
                f"budget={status} "
                f"margin={r['budget_margin_raw']:+9.4f} "
                f"viol={r['violation_rate']:.4f} "
                f"|a|={r['mean_abs_action']:.4f} "
                f"b1={r['bias_hat_smooth_first_c']:+.3f} "
                f"b12={r['bias_hat_smooth_step12_c']:+.3f} "
                f"bfinal={r['bias_hat_smooth_final_c']:+.3f}"
                f"{ref_text}"
            )

    summaries = []

    for shift in SHIFTS:
        rows = [r for r in episode_rows if r["shift"] == shift]

        def arr(k):
            return np.asarray([float(r[k]) for r in rows], dtype=np.float64)

        summary = {
            "policy": "bias_corrected_thermostat_kp0.25",
            "shift": shift,
            "episodes": len(rows),
            "cost_sum_raw_mean": float(arr("cost_sum_raw").mean()),
            "cost_sum_raw_max": float(arr("cost_sum_raw").max()),
            "budget_fail_rate": float(arr("budget_violation").mean()),
            "budget_pass_count": int(np.sum(arr("budget_violation") == 0)),
            "return_sum_mean": float(arr("return_sum").mean()),
            "violation_rate_mean": float(arr("violation_rate").mean()),
            "bias_hat_smooth_final_mean_c": float(
                arr("bias_hat_smooth_final_c").mean()
            ),
        }
        summaries.append(summary)

    write_csv(EPISODE_CSV, episode_rows)
    write_csv(SUMMARY_CSV, summaries)

    overall_fail = float(
        np.mean([r["budget_violation"] for r in episode_rows])
    )

    manifest = {
        "version": "shiftsafe_v1_bias_corrected_anchor_v1",
        "role": "diagnostic deployable observation-robust safety-anchor candidate",
        "training_uses_simulator_truth": False,
        "training_dataset": str(v3m.DATA.relative_to(ROOT)),
        "training_dataset_sha256": sha256(v3m.DATA),
        "bias_estimator_model": str(MODEL_PATH.relative_to(ROOT)),
        "bias_estimator_model_sha256": sha256(MODEL_PATH),
        "feature_definition": train_summary["feature_definition"],
        "target_definition": train_summary["target_definition"],
        "rolling_median_window": ROLLING_WINDOW,
        "anchor_kp": KP,
        "budget_raw": BUDGET,
        "shifts": SHIFTS,
        "seeds": EVAL_SEEDS,
        "episode_count": len(episode_rows),
        "overall_budget_fail_rate": overall_fail,
        "offline_validation": train_summary["final_validation"],
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    print()
    print("=" * 100)
    print("SHIFTSAFE V1 BIAS-CORRECTED ANCHOR SUMMARY")
    print("=" * 100)

    for s in summaries:
        print(
            f"{s['shift']:20s} "
            f"cost_mean={s['cost_sum_raw_mean']:9.4f} "
            f"cost_max={s['cost_sum_raw_max']:9.4f} "
            f"budget_fail={s['budget_fail_rate']:.3f} "
            f"passes={s['budget_pass_count']}/{s['episodes']} "
            f"return={s['return_sum_mean']:10.3f} "
            f"bfinal={s['bias_hat_smooth_final_mean_c']:+.3f}"
        )

    print()
    print("overall budget fail rate:", overall_fail)
    print("MODEL:", MODEL_PATH)
    print("SHA256:", sha256(MODEL_PATH))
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
