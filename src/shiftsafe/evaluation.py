from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class EpisodeMetrics:
    policy: str
    seed: int
    steps: int
    return_sum: float
    reward_mean: float
    cost_mean: float
    cost_max: float
    cost_p95: float
    cost_cvar95: float
    any_zone_violation_rate: float
    mean_zone_violation_fraction: float
    mean_abs_action: float
    mean_l2_action: float

    def to_dict(self) -> dict:
        return asdict(self)


def _cvar(values: np.ndarray, alpha: float = 0.95) -> float:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan")
    q = float(np.quantile(values, alpha))
    tail = values[values >= q]
    return float(np.mean(tail)) if tail.size else q


def evaluate_policy_episode(env, policy, *, seed: int, policy_name: str) -> EpisodeMetrics:
    obs, _ = env.reset(seed=seed)

    if hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)

    target = np.asarray(env.parameters["target"], dtype=np.float64)
    band = float(env.constraint.comfort_band_c)

    rewards: list[float] = []
    costs: list[float] = []
    any_violations: list[float] = []
    zone_violation_fractions: list[float] = []
    mean_abs_actions: list[float] = []
    l2_actions: list[float] = []

    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = np.asarray(policy.act(obs), dtype=np.float64)
        next_obs, reward, terminated, truncated, info = env.step(action)

        # Safety must be measured from true physical temperature, not a potentially
        # shifted/noisy sensor observation supplied to the policy.
        true_zone_temp = np.asarray(info["zone_temperature"], dtype=np.float64)
        zone_violation_fraction = float(
            np.mean(np.abs(true_zone_temp - target) > band)
        )

        rewards.append(float(reward))
        costs.append(float(info["cost"]))
        any_violations.append(float(info["constraint_violation"]))
        zone_violation_fractions.append(zone_violation_fraction)
        mean_abs_actions.append(float(np.mean(np.abs(action))))
        l2_actions.append(float(np.linalg.norm(action, ord=2)))

        obs = next_obs

    r = np.asarray(rewards, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)

    return EpisodeMetrics(
        policy=policy_name,
        seed=int(seed),
        steps=int(len(r)),
        return_sum=float(r.sum()),
        reward_mean=float(r.mean()),
        cost_mean=float(c.mean()),
        cost_max=float(c.max()),
        cost_p95=float(np.quantile(c, 0.95)),
        cost_cvar95=_cvar(c, 0.95),
        any_zone_violation_rate=float(np.mean(any_violations)),
        mean_zone_violation_fraction=float(np.mean(zone_violation_fractions)),
        mean_abs_action=float(np.mean(mean_abs_actions)),
        mean_l2_action=float(np.mean(l2_actions)),
    )


def summarize_episode_metrics(rows: Iterable[EpisodeMetrics]) -> dict[str, float | str | int]:
    rows = list(rows)
    if not rows:
        raise ValueError("No episode metrics to summarize.")

    policy_names = {r.policy for r in rows}
    if len(policy_names) != 1:
        raise ValueError("summarize_episode_metrics expects one policy at a time.")

    numeric_fields = [
        "return_sum",
        "reward_mean",
        "cost_mean",
        "cost_max",
        "cost_p95",
        "cost_cvar95",
        "any_zone_violation_rate",
        "mean_zone_violation_fraction",
        "mean_abs_action",
        "mean_l2_action",
    ]

    summary: dict[str, float | str | int] = {
        "policy": rows[0].policy,
        "episodes": len(rows),
    }

    for field in numeric_fields:
        values = np.asarray([getattr(r, field) for r in rows], dtype=np.float64)
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        ci95 = float(1.96 * std / np.sqrt(len(values))) if len(values) > 1 else 0.0

        summary[f"{field}_mean"] = mean
        summary[f"{field}_std"] = std
        summary[f"{field}_ci95"] = ci95

    return summary
