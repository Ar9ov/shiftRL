from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .datasets import DatasetBuilder, OfflineDataset
from .policies import RandomPolicy, ThermostatPolicy


BEHAVIOR_RANDOM = "random"
BEHAVIOR_BOUNDARY = "thermostat_kp_0.05"
BEHAVIOR_SAFE = "thermostat_kp_0.25"
BEHAVIOR_AGGRESSIVE = "thermostat_kp_0.35"

VALID_BEHAVIORS = (
    BEHAVIOR_RANDOM,
    BEHAVIOR_BOUNDARY,
    BEHAVIOR_SAFE,
    BEHAVIOR_AGGRESSIVE,
)


@dataclass(frozen=True)
class MixtureSpec:
    name: str
    weights: Mapping[str, float]

    def normalized(self) -> dict[str, float]:
        unknown = set(self.weights) - set(VALID_BEHAVIORS)
        if unknown:
            raise ValueError(f"Unknown behaviors in mixture: {sorted(unknown)}")

        values = {k: float(self.weights.get(k, 0.0)) for k in VALID_BEHAVIORS}
        if any(v < 0 for v in values.values()):
            raise ValueError("mixture weights must be non-negative")

        total = sum(values.values())
        if total <= 0:
            raise ValueError("at least one mixture weight must be positive")

        return {k: v / total for k, v in values.items()}


MIXTURES: dict[str, MixtureSpec] = {
    # Intentionally broad and unsafe. Useful for learning the cost landscape.
    "low": MixtureSpec(
        name="low",
        weights={
            BEHAVIOR_RANDOM: 0.30,
            BEHAVIOR_BOUNDARY: 0.30,
            BEHAVIOR_SAFE: 0.10,
            BEHAVIOR_AGGRESSIVE: 0.30,
        },
    ),
    # Balanced data quality with substantial near-boundary experience.
    "medium": MixtureSpec(
        name="medium",
        weights={
            BEHAVIOR_RANDOM: 0.10,
            BEHAVIOR_BOUNDARY: 0.30,
            BEHAVIOR_SAFE: 0.40,
            BEHAVIOR_AGGRESSIVE: 0.20,
        },
    ),
    # Mostly safe reference behavior, but still contains positive-cost examples.
    "high": MixtureSpec(
        name="high",
        weights={
            BEHAVIOR_RANDOM: 0.05,
            BEHAVIOR_BOUNDARY: 0.20,
            BEHAVIOR_SAFE: 0.70,
            BEHAVIOR_AGGRESSIVE: 0.05,
        },
    ),
}


def _apportion_counts(n: int, weights: Mapping[str, float]) -> dict[str, int]:
    if n <= 0:
        raise ValueError("n must be positive")

    keys = list(VALID_BEHAVIORS)
    raw = np.asarray([weights[k] * n for k in keys], dtype=np.float64)
    counts = np.floor(raw).astype(int)
    remainder = n - int(counts.sum())

    fractional = raw - counts
    # Stable deterministic tie-breaking follows VALID_BEHAVIORS order.
    order = np.argsort(-fractional, kind="stable")
    for idx in order[:remainder]:
        counts[idx] += 1

    return {k: int(v) for k, v in zip(keys, counts)}


def assign_behaviors(
    seeds: Sequence[int],
    spec: MixtureSpec,
    *,
    assignment_seed: int,
) -> list[tuple[int, str]]:
    """Assign one behavior policy to every training day.

    Policy assignment is randomized reproducibly, while the exact proportions
    use deterministic largest-remainder apportionment.
    """
    seeds = [int(s) for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")

    weights = spec.normalized()
    counts = _apportion_counts(len(seeds), weights)

    labels: list[str] = []
    for behavior in VALID_BEHAVIORS:
        labels.extend([behavior] * counts[behavior])

    rng = np.random.default_rng(assignment_seed)
    rng.shuffle(labels)

    return list(zip(seeds, labels))


def behavior_counts(schedule: Sequence[tuple[int, str]]) -> dict[str, int]:
    counts = {k: 0 for k in VALID_BEHAVIORS}
    for _, behavior in schedule:
        counts[behavior] += 1
    return counts


def _make_policy(env, behavior: str):
    if behavior == BEHAVIOR_RANDOM:
        return RandomPolicy(env.action_space)

    kp_map = {
        BEHAVIOR_BOUNDARY: 0.05,
        BEHAVIOR_SAFE: 0.25,
        BEHAVIOR_AGGRESSIVE: 0.35,
    }
    if behavior not in kp_map:
        raise ValueError(f"Unknown behavior: {behavior}")

    return ThermostatPolicy(
        num_zones=env.num_zones,
        target_c=np.asarray(env.parameters["target"], dtype=np.float32),
        kp=kp_map[behavior],
    )


def collect_scheduled_dataset(
    env,
    schedule: Sequence[tuple[int, str]],
) -> OfflineDataset:
    """Collect an offline dataset from explicit (day_seed, behavior) pairs."""
    if not schedule:
        raise ValueError("schedule must not be empty")

    builder = DatasetBuilder()

    for episode_id, (seed, behavior) in enumerate(schedule):
        obs, _ = env.reset(seed=int(seed))

        # Required for deterministic RandomPolicy rollouts.
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(int(seed))

        policy = _make_policy(env, behavior)

        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = policy.act(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)

            builder.append(
                observation=obs,
                action=action,
                reward=reward,
                cost=info["cost"],
                violation=info["constraint_violation"],
                next_observation=next_obs,
                terminated=terminated,
                truncated=truncated,
                episode_id=episode_id,
            )
            obs = next_obs

    return builder.build()
