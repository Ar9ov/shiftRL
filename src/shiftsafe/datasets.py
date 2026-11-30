from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import platform
import sys

import numpy as np


@dataclass
class OfflineDataset:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    costs: np.ndarray
    violations: np.ndarray
    next_observations: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    episode_ids: np.ndarray

    def validate(self) -> None:
        arrays = {
            "observations": self.observations,
            "actions": self.actions,
            "rewards": self.rewards,
            "costs": self.costs,
            "violations": self.violations,
            "next_observations": self.next_observations,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "episode_ids": self.episode_ids,
        }
        lengths = {name: len(arr) for name, arr in arrays.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Dataset arrays have inconsistent lengths: {lengths}")

        if self.observations.ndim != 2:
            raise ValueError("observations must have shape [N, obs_dim]")
        if self.next_observations.shape != self.observations.shape:
            raise ValueError("next_observations must match observations shape")
        if self.actions.ndim != 2:
            raise ValueError("actions must have shape [N, action_dim]")
        if np.any(self.costs < 0):
            raise ValueError("costs must be non-negative")


class DatasetBuilder:
    def __init__(self) -> None:
        self._rows: dict[str, list[Any]] = {
            "observations": [],
            "actions": [],
            "rewards": [],
            "costs": [],
            "violations": [],
            "next_observations": [],
            "terminated": [],
            "truncated": [],
            "episode_ids": [],
        }

    def append(
        self,
        *,
        observation,
        action,
        reward,
        cost,
        violation,
        next_observation,
        terminated,
        truncated,
        episode_id,
    ) -> None:
        self._rows["observations"].append(np.asarray(observation, dtype=np.float32))
        self._rows["actions"].append(np.asarray(action, dtype=np.float32))
        self._rows["rewards"].append(float(reward))
        self._rows["costs"].append(float(cost))
        self._rows["violations"].append(bool(violation))
        self._rows["next_observations"].append(np.asarray(next_observation, dtype=np.float32))
        self._rows["terminated"].append(bool(terminated))
        self._rows["truncated"].append(bool(truncated))
        self._rows["episode_ids"].append(int(episode_id))

    def build(self) -> OfflineDataset:
        ds = OfflineDataset(
            observations=np.asarray(self._rows["observations"], dtype=np.float32),
            actions=np.asarray(self._rows["actions"], dtype=np.float32),
            rewards=np.asarray(self._rows["rewards"], dtype=np.float32),
            costs=np.asarray(self._rows["costs"], dtype=np.float32),
            violations=np.asarray(self._rows["violations"], dtype=np.bool_),
            next_observations=np.asarray(self._rows["next_observations"], dtype=np.float32),
            terminated=np.asarray(self._rows["terminated"], dtype=np.bool_),
            truncated=np.asarray(self._rows["truncated"], dtype=np.bool_),
            episode_ids=np.asarray(self._rows["episode_ids"], dtype=np.int32),
        )
        ds.validate()
        return ds


def collect_dataset(env, policy, *, episodes: int, base_seed: int = 0) -> OfflineDataset:
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    builder = DatasetBuilder()

    for episode_id in range(episodes):
        seed = base_seed + episode_id

        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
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


def save_dataset(
    path: str | Path,
    dataset: OfflineDataset,
    *,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    dataset.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        path,
        observations=dataset.observations,
        actions=dataset.actions,
        rewards=dataset.rewards,
        costs=dataset.costs,
        violations=dataset.violations,
        next_observations=dataset.next_observations,
        terminated=dataset.terminated,
        truncated=dataset.truncated,
        episode_ids=dataset.episode_ids,
    )

    meta = {
        "num_transitions": int(len(dataset.rewards)),
        "observation_shape": list(dataset.observations.shape[1:]),
        "action_shape": list(dataset.actions.shape[1:]),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    if metadata:
        meta.update(metadata)

    metadata_path = path.with_suffix(".json")
    metadata_path.write_text(json.dumps(meta, indent=2, sort_keys=True))
    return path, metadata_path


def load_dataset(path: str | Path) -> OfflineDataset:
    with np.load(path) as data:
        ds = OfflineDataset(
            observations=data["observations"],
            actions=data["actions"],
            rewards=data["rewards"],
            costs=data["costs"],
            violations=data["violations"],
            next_observations=data["next_observations"],
            terminated=data["terminated"],
            truncated=data["truncated"],
            episode_ids=data["episode_ids"],
        )
    ds.validate()
    return ds
