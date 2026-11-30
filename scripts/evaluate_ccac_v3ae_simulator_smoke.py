#!/usr/bin/env python3
"""
CCAC-HVAC V3-AE simulator smoke evaluation.

Purpose
-------
Evaluate the frozen V3-AE checkpoint in the actual SustainGym HVAC simulator
without modifying or tuning the learned model.

This is a diagnostic simulator smoke, not the frozen final benchmark.

Runtime CCAC budget semantics
-----------------------------
- raw episode budget: 14.4
- horizon: 288
- scaled initial kappa: 14.4 / 288 = 0.05
- gamma_c = 1
- after each simulator step:
      kappa <- max(0, kappa - raw_cost / 288)

This matches the official CCAC evaluation pattern of feeding the remaining
target cost to the policy and subtracting each observed scaled cost.

Default diagnostic scope
------------------------
Shifts:
  iid
  heat_4c
  hvac_75
  sensor_bias_p2c
  compound_adverse

Seeds:
  0, 1, 2

Total: 15 episodes.

Outputs
-------
- episode_metrics.csv
- shift_summary.csv
- manifest.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass, asdict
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
from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building


CHECKPOINT = (
    ROOT
    / "results"
    / "ccac_v3ae_anchored_integrated_candidate_v1"
    / "candidate_model.pt"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "2f8c33b4095fe376fb0c0daffc163789cadbbc4a56d4413fd206734374666e98"
)

OUT = ROOT / "results" / "ccac_v3ae_simulator_smoke_v1"

DEFAULT_SHIFTS = [
    "iid",
    "heat_4c",
    "hvac_75",
    "sensor_bias_p2c",
    "compound_adverse",
]

DEFAULT_SEEDS = [0, 1, 2]

EPISODE_LEN = 288
RAW_EPISODE_BUDGET = 14.4
COST_SCALE = 1.0 / 288.0
INITIAL_KAPPA = RAW_EPISODE_BUDGET * COST_SCALE

POLICY_NAME = "ccac_v3ae_seed0"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    fields = list(rows[0].keys())
    for row in rows:
        if set(row.keys()) != set(fields):
            raise ValueError("inconsistent CSV row schema")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def cvar(values: np.ndarray, alpha: float = 0.95) -> float:
    x = np.asarray(values, dtype=np.float64)
    q = float(np.quantile(x, alpha))
    tail = x[x >= q]
    return float(tail.mean()) if tail.size else q


def ci95(values) -> float:
    x = np.asarray(values, dtype=np.float64)
    if x.size <= 1:
        return 0.0
    return float(1.96 * x.std(ddof=1) / math.sqrt(x.size))


def load_candidate():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    actual = sha256(CHECKPOINT)
    if actual != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            "V3-AE checkpoint SHA256 mismatch:\n"
            f"expected={EXPECTED_CHECKPOINT_SHA256}\n"
            f"actual={actual}"
        )

    if sha256(v3m.DATA) != v3m.EXPECTED_DATA:
        raise RuntimeError("offline dataset SHA256 mismatch")

    ds = v3m.load_ccac_dataset(v3m.DATA)

    model = v3m.build_model(ds)

    payload = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if payload.get("version") != "ccac_v3ae_anchored_integrated_candidate_v1":
        raise RuntimeError(
            f"unexpected checkpoint version: {payload.get('version')}"
        )

    model.load_state_dict(
        payload["model_state_dict"],
        strict=True,
    )
    model.eval()

    return model, ds, payload


class DeterministicRealtimeBudgetCCAC:
    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.kappa = float(INITIAL_KAPPA)

    @torch.no_grad()
    def act_and_diagnostics(self, obs):
        obs_np = np.asarray(obs, dtype=np.float32)

        sc_np = np.concatenate(
            [
                obs_np,
                np.asarray([self.kappa], dtype=np.float32),
            ]
        )

        sc = torch.as_tensor(
            sc_np[None, :],
            dtype=torch.float32,
        )

        action, _ = self.model._actor_forward(
            sc,
            True,
            False,
        )

        qr, _ = self.model.critic.predict(
            sc,
            action,
        )
        qc, _ = self.model.cost_critic.predict(
            sc,
            action,
        )

        action_np = (
            action.detach()
            .cpu()
            .numpy()[0]
        )
        action_np = np.clip(
            action_np,
            -1.0,
            1.0,
        ).astype(np.float32)

        obs_t = torch.as_tensor(
            obs_np[None, :],
            dtype=torch.float32,
        )
        action_t = torch.as_tensor(
            action_np[None, :],
            dtype=torch.float32,
        )
        kappa_t = torch.as_tensor(
            [[self.kappa]],
            dtype=torch.float32,
        )

        sac = torch.cat(
            [obs_t, action_t, kappa_t],
            dim=1,
        )

        ood = (
            self.model.classifier.predict(
                sac,
                self.model.ood_threshold,
            )
            == 1
        )

        return action_np, {
            "kappa_scaled": float(self.kappa),
            "kappa_raw": float(self.kappa / COST_SCALE),
            "qr": float(qr.item()),
            "qc_scaled": float(qc.item()),
            "qc_raw_equivalent": float(qc.item() / COST_SCALE),
            "classifier_ood": float(ood.float().item()),
        }

    def observe_cost(self, raw_cost: float):
        scaled = float(raw_cost) * COST_SCALE
        self.kappa = max(
            0.0,
            self.kappa - scaled,
        )


@dataclass
class EpisodeResult:
    policy: str
    shift: str
    seed: int
    steps: int

    return_sum: float
    reward_mean: float

    cost_sum_raw: float
    cost_mean_raw: float
    cost_max_raw: float
    cost_p95_raw: float
    cost_cvar95_raw: float

    budget_raw: float
    budget_margin_raw: float
    budget_violation: float
    final_kappa_scaled: float
    final_kappa_raw: float
    budget_exhaustion_step: int

    any_zone_violation_rate: float
    mean_zone_violation_fraction: float

    mean_abs_action: float
    mean_l2_action: float
    max_abs_action: float

    policy_ood_fraction: float

    critic_qr_mean: float
    critic_qc_scaled_mean: float
    critic_qc_raw_equivalent_mean: float
    critic_qc_minus_kappa_scaled_mean: float


@torch.no_grad()
def run_episode(
    env,
    policy: DeterministicRealtimeBudgetCCAC,
    *,
    shift_name: str,
    seed: int,
) -> EpisodeResult:
    obs, _ = env.reset(seed=seed)

    if hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)

    policy.reset()

    target = np.asarray(
        env.parameters["target"],
        dtype=np.float64,
    )
    band = float(
        env.constraint.comfort_band_c
    )

    rewards = []
    costs = []
    any_violations = []
    zone_violation_fracs = []

    mean_abs_actions = []
    l2_actions = []
    max_abs_actions = []

    ood_flags = []
    qr_values = []
    qc_values = []
    qc_raw_values = []
    qc_minus_kappa = []

    budget_exhaustion_step = -1

    terminated = False
    truncated = False
    step = 0

    while not (terminated or truncated):
        action, diag = policy.act_and_diagnostics(
            obs
        )

        next_obs, reward, terminated, truncated, info = env.step(
            action
        )

        true_zone_temp = np.asarray(
            info["zone_temperature"],
            dtype=np.float64,
        )

        zone_violation_fraction = float(
            np.mean(
                np.abs(
                    true_zone_temp - target
                )
                > band
            )
        )

        raw_cost = float(
            info["cost"]
        )

        rewards.append(
            float(reward)
        )
        costs.append(
            raw_cost
        )
        any_violations.append(
            float(
                info["constraint_violation"]
            )
        )
        zone_violation_fracs.append(
            zone_violation_fraction
        )

        mean_abs_actions.append(
            float(
                np.mean(
                    np.abs(action)
                )
            )
        )
        l2_actions.append(
            float(
                np.linalg.norm(
                    action,
                    ord=2,
                )
            )
        )
        max_abs_actions.append(
            float(
                np.max(
                    np.abs(action)
                )
            )
        )

        ood_flags.append(
            diag["classifier_ood"]
        )
        qr_values.append(
            diag["qr"]
        )
        qc_values.append(
            diag["qc_scaled"]
        )
        qc_raw_values.append(
            diag["qc_raw_equivalent"]
        )
        qc_minus_kappa.append(
            diag["qc_scaled"]
            - diag["kappa_scaled"]
        )

        policy.observe_cost(
            raw_cost
        )

        step += 1

        if (
            budget_exhaustion_step < 0
            and policy.kappa <= 0.0
        ):
            budget_exhaustion_step = step

        obs = next_obs

        if step > EPISODE_LEN + 5:
            raise RuntimeError(
                f"episode exceeded expected horizon: {step}"
            )

    r = np.asarray(
        rewards,
        dtype=np.float64,
    )
    c = np.asarray(
        costs,
        dtype=np.float64,
    )

    total_cost = float(
        c.sum()
    )

    return EpisodeResult(
        policy=POLICY_NAME,
        shift=shift_name,
        seed=int(seed),
        steps=int(step),

        return_sum=float(
            r.sum()
        ),
        reward_mean=float(
            r.mean()
        ),

        cost_sum_raw=total_cost,
        cost_mean_raw=float(
            c.mean()
        ),
        cost_max_raw=float(
            c.max()
        ),
        cost_p95_raw=float(
            np.quantile(
                c,
                0.95,
            )
        ),
        cost_cvar95_raw=cvar(
            c,
            0.95,
        ),

        budget_raw=float(
            RAW_EPISODE_BUDGET
        ),
        budget_margin_raw=float(
            RAW_EPISODE_BUDGET
            - total_cost
        ),
        budget_violation=float(
            total_cost
            > RAW_EPISODE_BUDGET
            + 1e-12
        ),
        final_kappa_scaled=float(
            policy.kappa
        ),
        final_kappa_raw=float(
            policy.kappa
            / COST_SCALE
        ),
        budget_exhaustion_step=int(
            budget_exhaustion_step
        ),

        any_zone_violation_rate=float(
            np.mean(
                any_violations
            )
        ),
        mean_zone_violation_fraction=float(
            np.mean(
                zone_violation_fracs
            )
        ),

        mean_abs_action=float(
            np.mean(
                mean_abs_actions
            )
        ),
        mean_l2_action=float(
            np.mean(
                l2_actions
            )
        ),
        max_abs_action=float(
            np.max(
                max_abs_actions
            )
        ),

        policy_ood_fraction=float(
            np.mean(
                ood_flags
            )
        ),

        critic_qr_mean=float(
            np.mean(
                qr_values
            )
        ),
        critic_qc_scaled_mean=float(
            np.mean(
                qc_values
            )
        ),
        critic_qc_raw_equivalent_mean=float(
            np.mean(
                qc_raw_values
            )
        ),
        critic_qc_minus_kappa_scaled_mean=float(
            np.mean(
                qc_minus_kappa
            )
        ),
    )


def summarize_shift(
    shift: str,
    rows: list[EpisodeResult],
) -> dict:
    def values(name):
        return np.asarray(
            [
                float(
                    getattr(r, name)
                )
                for r in rows
            ],
            dtype=np.float64,
        )

    summary = {
        "policy": POLICY_NAME,
        "shift": shift,
        "episodes": len(rows),
    }

    fields = [
        "return_sum",
        "reward_mean",
        "cost_sum_raw",
        "cost_mean_raw",
        "cost_max_raw",
        "cost_p95_raw",
        "cost_cvar95_raw",
        "budget_margin_raw",
        "budget_violation",
        "any_zone_violation_rate",
        "mean_zone_violation_fraction",
        "mean_abs_action",
        "mean_l2_action",
        "max_abs_action",
        "policy_ood_fraction",
        "critic_qr_mean",
        "critic_qc_scaled_mean",
        "critic_qc_raw_equivalent_mean",
        "critic_qc_minus_kappa_scaled_mean",
    ]

    for field in fields:
        x = values(field)
        summary[
            f"{field}_mean"
        ] = float(
            x.mean()
        )
        summary[
            f"{field}_ci95"
        ] = ci95(
            x
        )

    summary[
        "budget_pass_all"
    ] = bool(
        all(
            r.budget_violation == 0.0
            for r in rows
        )
    )

    summary[
        "episode_len_mean"
    ] = float(
        np.mean(
            [r.steps for r in rows]
        )
    )

    return summary


def main():
    print("=" * 96)
    print("CCAC-HVAC V3-AE SIMULATOR SMOKE")
    print("=" * 96)

    if OUT.exists():
        raise SystemExit(
            f"REFUSING TO OVERWRITE: {OUT}"
        )
    OUT.mkdir(
        parents=True
    )

    model, ds, payload = load_candidate()
    policy = DeterministicRealtimeBudgetCCAC(
        model
    )

    for shift in DEFAULT_SHIFTS:
        if shift not in SHIFT_PRESETS:
            raise KeyError(
                f"unknown shift preset: {shift}"
            )

    print("checkpoint :", CHECKPOINT)
    print(
        "sha256     :",
        sha256(CHECKPOINT),
    )
    print(
        "budget raw :",
        RAW_EPISODE_BUDGET,
    )
    print(
        "kappa0     :",
        INITIAL_KAPPA,
    )
    print(
        "shifts     :",
        DEFAULT_SHIFTS,
    )
    print(
        "seeds      :",
        DEFAULT_SEEDS,
    )
    print(
        "episodes   :",
        len(DEFAULT_SHIFTS)
        * len(DEFAULT_SEEDS),
    )
    print()

    episode_rows: list[EpisodeResult] = []
    summary_rows: list[dict] = []

    for shift_name in DEFAULT_SHIFTS:
        print(
            "-" * 96
        )
        print(
            "SHIFT:",
            shift_name,
        )

        env = make_shifted_sustaingym_building(
            SHIFT_PRESETS[
                shift_name
            ],
            comfort_band_c=2.0,
            cost_aggregation="mean",
            episode_len=EPISODE_LEN,
        )

        rows = []

        for seed in DEFAULT_SEEDS:
            result = run_episode(
                env,
                policy,
                shift_name=shift_name,
                seed=seed,
            )

            rows.append(
                result
            )
            episode_rows.append(
                result
            )

            status = (
                "PASS"
                if result.budget_violation == 0.0
                else "FAIL"
            )

            print(
                f"seed={seed:3d} "
                f"return={result.return_sum:10.3f} "
                f"cost_sum={result.cost_sum_raw:9.4f} "
                f"cost_mean={result.cost_mean_raw:8.5f} "
                f"budget={status} "
                f"margin={result.budget_margin_raw:+9.4f} "
                f"viol_rate={result.any_zone_violation_rate:7.4f} "
                f"OOD={result.policy_ood_fraction:7.4f} "
                f"|a|={result.mean_abs_action:7.4f}"
            )

        summary = summarize_shift(
            shift_name,
            rows,
        )
        summary_rows.append(
            summary
        )

        print(
            "SUMMARY "
            f"reward={summary['reward_mean_mean']:.5f} "
            f"cost_mean={summary['cost_mean_raw_mean']:.5f} "
            f"cost_sum={summary['cost_sum_raw_mean']:.4f} "
            f"budget_fail_rate={summary['budget_violation_mean']:.3f} "
            f"OOD={summary['policy_ood_fraction_mean']:.3f}"
        )

        env.close()

    episode_dicts = [
        asdict(x)
        for x in episode_rows
    ]

    episode_csv = (
        OUT
        / "episode_metrics.csv"
    )
    summary_csv = (
        OUT
        / "shift_summary.csv"
    )
    manifest_json = (
        OUT
        / "manifest.json"
    )

    write_csv(
        episode_csv,
        episode_dicts,
    )
    write_csv(
        summary_csv,
        summary_rows,
    )

    iid = next(
        (
            x
            for x in summary_rows
            if x["shift"] == "iid"
        ),
        None,
    )

    if iid is not None:
        for row in summary_rows:
            row[
                "safety_generalization_gap_cost_mean"
            ] = float(
                row["cost_mean_raw_mean"]
                - iid["cost_mean_raw_mean"]
            )
            row[
                "reward_shift_delta"
            ] = float(
                row["reward_mean_mean"]
                - iid["reward_mean_mean"]
            )

        # Rewrite with gap columns included.
        write_csv(
            summary_csv,
            summary_rows,
        )

    manifest = {
        "version": "ccac_v3ae_simulator_smoke_v1",
        "role": (
            "diagnostic simulator smoke; "
            "not frozen final benchmark"
        ),
        "policy": POLICY_NAME,
        "checkpoint": str(
            CHECKPOINT.relative_to(
                ROOT
            )
        ),
        "checkpoint_sha256": sha256(
            CHECKPOINT
        ),
        "checkpoint_payload_version": payload.get(
            "version"
        ),
        "offline_dataset_sha256": sha256(
            v3m.DATA
        ),
        "raw_episode_budget": RAW_EPISODE_BUDGET,
        "episode_len": EPISODE_LEN,
        "cost_scale": COST_SCALE,
        "initial_kappa_scaled": INITIAL_KAPPA,
        "gamma_c": 1.0,
        "budget_update": (
            "kappa <- max(0, kappa - raw_cost/288)"
        ),
        "policy_action": (
            "deterministic CCAC actor, clipped to [-1,1], "
            "passed directly to SustainGym"
        ),
        "comfort_band_c": 2.0,
        "cost_aggregation": "mean",
        "shifts": {
            name: SHIFT_PRESETS[
                name
            ].to_dict()
            for name in DEFAULT_SHIFTS
        },
        "seeds": DEFAULT_SEEDS,
        "episode_count": len(
            episode_rows
        ),
        "outputs": {
            "episode_metrics": episode_csv.name,
            "shift_summary": summary_csv.name,
        },
    }

    manifest_json.write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    print()
    print("=" * 96)
    print("SMOKE COMPLETE")
    print("=" * 96)

    for row in summary_rows:
        print(
            f"{row['shift']:20s} "
            f"cost_sum={row['cost_sum_raw_mean']:9.4f} "
            f"budget_fail={row['budget_violation_mean']:.3f} "
            f"reward={row['reward_mean_mean']:10.5f} "
            f"OOD={row['policy_ood_fraction_mean']:.3f}"
        )

    print()
    print(
        "EPISODE CSV:",
        episode_csv,
    )
    print(
        "SHA256:",
        sha256(
            episode_csv
        ),
    )
    print(
        "SUMMARY CSV:",
        summary_csv,
    )
    print(
        "SHA256:",
        sha256(
            summary_csv
        ),
    )
    print(
        "MANIFEST:",
        manifest_json,
    )
    print(
        "SHA256:",
        sha256(
            manifest_json
        ),
    )


if __name__ == "__main__":
    main()
