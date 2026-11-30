from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Policy(Protocol):
    def act(self, observation: np.ndarray) -> np.ndarray:
        ...


@dataclass
class RandomPolicy:
    action_space: object

    def act(self, observation: np.ndarray) -> np.ndarray:
        del observation
        return np.asarray(self.action_space.sample(), dtype=np.float32)


@dataclass
class ZeroPolicy:
    action_shape: tuple[int, ...]

    def act(self, observation: np.ndarray) -> np.ndarray:
        del observation
        return np.zeros(self.action_shape, dtype=np.float32)


@dataclass
class ThermostatPolicy:
    """Simple proportional behavior-policy baseline."""

    num_zones: int
    target_c: float | np.ndarray
    kp: float = 0.35

    def act(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        zone_temp = obs[: self.num_zones]

        target = np.asarray(self.target_c, dtype=np.float32)
        if target.ndim == 0:
            target = np.full(self.num_zones, float(target), dtype=np.float32)

        action = self.kp * (target - zone_temp)
        return np.clip(action, -1.0, 1.0).astype(np.float32)
