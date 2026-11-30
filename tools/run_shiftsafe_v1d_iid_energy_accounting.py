#!/usr/bin/env python3
"""
ShiftSafe V1-D: exact IID energy-accounting audit for the frozen V1-B backbone
and the V1-C uniform attenuation probe.

Purpose
-------
The installed SustainGym reward is:
    r_t = -q_rate * ||a_t||_2 - error_rate * ||T_{t+1}-target||_2
with q_rate=(1-reward_beta)*24 and error_rate=reward_beta.

That reward's "power_consumption" term is based on normalized action magnitude,
not integrated physical-scale HVAC energy.

This audit reports BOTH:
  1) exact environment reward decomposition
  2) HVAC command-energy proxy in kWh:
         sum_t sum_i |a_{t,i}| * max_power * dt / 3.6e6

The proxy follows the environment's own action scaling (action*max_power).
It should be interpreted as commanded HVAC power magnitude integrated over time,
not independently validated electrical meter energy.

Evaluation:
- IID only
- same six validation days used in V1-B/V1-C
- rho = [0, .025, .05, .075, .10, .15, .20]
- frozen V1-B estimator
- no final-test days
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
EXPECTED_FREEZE_SHA256 = (
    "f1886ea7a92c172b362ce751c3253b1f3e22da77732e60b3417925fcc9c4cdd2"
)

VALIDATION_DAYS = [3, 77, 150, 217, 290, 363]
RHOS = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]

BUDGET = 14.4
EPISODE_LEN = 288

OUT = ROOT / "results" / "shiftsafe_v1d_iid_energy_accounting_v1"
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
    val = set(split.validation)
    test = set(split.test)

    if not set(VALIDATION_DAYS).issubset(val):
        raise RuntimeError("configured days are not all validation days")

    overlap = set(VALIDATION_DAYS) & test
    if overlap:
        raise RuntimeError(f"final-test leakage: {sorted(overlap)}")


def load_frozen_model():
    if sha256(FROZEN_MODEL) != EXPECTED_MODEL_SHA256:
        raise RuntimeError("frozen model SHA256 mismatch")
    if sha256(FREEZE_MANIFEST) != EXPECTED_FREEZE_SHA256:
        raise RuntimeError("freeze manifest SHA256 mismatch")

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

    base = env.unwrapped
    max_power_w = float(base.maxpower)
    timestep_s = float(base.timestep)
    q_rate = float(base.q_rate)
    error_rate = float(base.error_rate)
    p = float(base.reward_pnorm)
    n = int(base.n)

    anchor = v1.BiasCorrectedThermostat(
        model,
        payload,
        np.asarray(env.parameters["target"], dtype=np.float32),
    )
    anchor.reset()

    reward_sum = 0.0
    comfort_reward_sum = 0.0
    action_reward_sum = 0.0
    cost_sum = 0.0

    abs_hvac_power_w_sum = 0.0
    signed_hvac_power_w_sum = 0.0
    action_l1_sum = 0.0
    action_l2_sum = 0.0
    error_l2_sum = 0.0

    terminated = False
    truncated = False
    steps = 0

    target = np.asarray(base.target, dtype=np.float64)
    ac_map = np.asarray(base.ac_map, dtype=np.float64)

    while not (terminated or truncated):
        a_anchor, _, _ = anchor.act(obs)
        action = ((1.0 - rho) * a_anchor).astype(np.float32)

        obs, reward, terminated, truncated, info = env.step(action)

        true_temp = np.asarray(info["zone_temperature"], dtype=np.float64)
        error = true_temp * ac_map - target * ac_map

        action64 = np.asarray(action, dtype=np.float64)

        action_l2 = float(np.linalg.norm(action64, ord=p))
        error_l2 = float(np.linalg.norm(error, ord=p))

        action_term = -q_rate * action_l2
        comfort_term = -error_rate * error_l2

        reconstructed = action_term + comfort_term

        if not np.isclose(reconstructed, float(reward), atol=1e-7, rtol=1e-6):
            raise RuntimeError(
                f"reward reconstruction mismatch: env={reward}, calc={reconstructed}"
            )

        reward_sum += float(reward)
        action_reward_sum += action_term
        comfort_reward_sum += comfort_term
        cost_sum += float(info["cost"])

        commanded_power_w = action64 * max_power_w

        abs_hvac_power_w_sum += float(np.sum(np.abs(commanded_power_w)))
        signed_hvac_power_w_sum += float(np.sum(commanded_power_w))
        action_l1_sum += float(np.sum(np.abs(action64)))
        action_l2_sum += action_l2
        error_l2_sum += error_l2

        steps += 1
        if steps > EPISODE_LEN + 5:
            raise RuntimeError("episode exceeded expected horizon")

    env.close()

    hvac_energy_proxy_kwh = (
        abs_hvac_power_w_sum * timestep_s / 3_600_000.0
    )

    signed_hvac_energy_kwh = (
        signed_hvac_power_w_sum * timestep_s / 3_600_000.0
    )

    return {
        "rho": float(rho),
        "seed": int(seed),
        "steps": int(steps),
        "num_zones": n,
        "max_power_w_per_zone": max_power_w,
        "timestep_s": timestep_s,
        "q_rate": q_rate,
        "error_rate": error_rate,
        "reward_pnorm": p,
        "return_sum": reward_sum,
        "reward_action_component_sum": action_reward_sum,
        "reward_comfort_component_sum": comfort_reward_sum,
        "action_l1_sum": action_l1_sum,
        "action_l2_sum": action_l2_sum,
        "temperature_error_l2_sum": error_l2_sum,
        "hvac_energy_proxy_kwh": hvac_energy_proxy_kwh,
        "signed_hvac_energy_kwh": signed_hvac_energy_kwh,
        "cost_sum_raw": cost_sum,
        "budget_raw": BUDGET,
        "budget_margin_raw": float(BUDGET - cost_sum),
        "budget_violation": float(cost_sum > BUDGET + 1e-12),
    }


def main():
    print("=" * 104)
    print("SHIFTSAFE V1-D: IID ENERGY ACCOUNTING")
    print("=" * 104)

    if OUT.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {OUT}")
    OUT.mkdir(parents=True)

    verify_validation_days()
    model, payload = load_frozen_model()

    rows = []

    for rho in RHOS:
        print()
        print("-" * 104)
        print(f"RHO={rho:.3f}")
        print("-" * 104)

        for seed in VALIDATION_DAYS:
            x = run_episode(seed, rho, model, payload)
            rows.append(x)

            print(
                f"seed={seed:4d} "
                f"return={x['return_sum']:10.3f} "
                f"energy_proxy={x['hvac_energy_proxy_kwh']:9.3f} kWh "
                f"comfortR={x['reward_comfort_component_sum']:10.3f} "
                f"actionR={x['reward_action_component_sum']:9.3f} "
                f"cost={x['cost_sum_raw']:8.4f} "
                f"{'PASS' if x['budget_violation'] == 0 else 'FAIL'}"
            )

    baseline = {
        int(r["seed"]): r
        for r in rows
        if abs(float(r["rho"])) < 1e-12
    }

    summaries = []

    for rho in RHOS:
        sr = [r for r in rows if abs(float(r["rho"]) - rho) < 1e-12]

        energy = np.asarray(
            [r["hvac_energy_proxy_kwh"] for r in sr],
            dtype=np.float64,
        )
        ret = np.asarray(
            [r["return_sum"] for r in sr],
            dtype=np.float64,
        )
        cost = np.asarray(
            [r["cost_sum_raw"] for r in sr],
            dtype=np.float64,
        )
        comfort = np.asarray(
            [r["reward_comfort_component_sum"] for r in sr],
            dtype=np.float64,
        )
        action_r = np.asarray(
            [r["reward_action_component_sum"] for r in sr],
            dtype=np.float64,
        )

        energy_delta_pct = []
        return_delta = []

        for r in sr:
            b = baseline[int(r["seed"])]
            eb = float(b["hvac_energy_proxy_kwh"])
            e = float(r["hvac_energy_proxy_kwh"])

            energy_delta_pct.append(
                100.0 * (e - eb) / eb
            )
            return_delta.append(
                float(r["return_sum"]) - float(b["return_sum"])
            )

        fail = np.asarray(
            [r["budget_violation"] for r in sr],
            dtype=np.float64,
        )

        summaries.append({
            "rho": float(rho),
            "episodes": len(sr),
            "return_sum_mean": float(ret.mean()),
            "return_delta_vs_anchor_mean": float(np.mean(return_delta)),
            "hvac_energy_proxy_kwh_mean": float(energy.mean()),
            "hvac_energy_delta_pct_vs_anchor_mean": float(
                np.mean(energy_delta_pct)
            ),
            "reward_comfort_component_mean": float(comfort.mean()),
            "reward_action_component_mean": float(action_r.mean()),
            "cost_sum_raw_mean": float(cost.mean()),
            "cost_sum_raw_max": float(cost.max()),
            "budget_fail_rate": float(fail.mean()),
        })

    write_csv(EPISODE_CSV, rows)
    write_csv(SUMMARY_CSV, summaries)

    manifest = {
        "version": "shiftsafe_v1d_iid_energy_accounting_v1",
        "role": "validation-only energy/reward decomposition audit",
        "final_test_used": False,
        "frozen_model_sha256": sha256(FROZEN_MODEL),
        "freeze_manifest_sha256": sha256(FREEZE_MANIFEST),
        "validation_days": VALIDATION_DAYS,
        "rhos": RHOS,
        "energy_metric": (
            "sum_t sum_i abs(action_i)*max_power_w*timestep_s/3.6e6"
        ),
        "energy_metric_interpretation": (
            "integrated commanded HVAC power magnitude proxy; "
            "not independently validated electrical meter energy"
        ),
        "episode_count": len(rows),
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    print()
    print("=" * 104)
    print("SHIFTSAFE V1-D IID ENERGY/REWARD SUMMARY")
    print("=" * 104)

    for s in summaries:
        print(
            f"rho={s['rho']:.3f} "
            f"return={s['return_sum_mean']:10.3f} "
            f"dR={s['return_delta_vs_anchor_mean']:+9.3f} "
            f"energy={s['hvac_energy_proxy_kwh_mean']:9.3f}kWh "
            f"dE={s['hvac_energy_delta_pct_vs_anchor_mean']:+7.3f}% "
            f"comfortR={s['reward_comfort_component_mean']:10.3f} "
            f"actionR={s['reward_action_component_mean']:9.3f} "
            f"cost_max={s['cost_sum_raw_max']:8.4f} "
            f"fail={s['budget_fail_rate']:.3f}"
        )

    print()
    print("EPISODE CSV:", EPISODE_CSV)
    print("SHA256:", sha256(EPISODE_CSV))
    print("SUMMARY CSV:", SUMMARY_CSV)
    print("SHA256:", sha256(SUMMARY_CSV))
    print("MANIFEST:", MANIFEST)
    print("SHA256:", sha256(MANIFEST))


if __name__ == "__main__":
    main()
