from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


Aggregation = Literal["mean", "max"]


@dataclass(frozen=True)
class ComfortMetrics:
    """Per-step comfort-constraint outputs."""

    cost: float
    violated: bool
    mean_excess_c: float
    max_excess_c: float
    mean_abs_deviation_c: float
    max_abs_deviation_c: float


@dataclass(frozen=True)
class ComfortConstraint:
    """Comfort-band constraint for a multi-zone building."""

    target_c: float | np.ndarray = 22.0
    comfort_band_c: float = 2.0
    aggregation: Aggregation = "mean"

    def __post_init__(self) -> None:
        if self.comfort_band_c < 0:
            raise ValueError("comfort_band_c must be non-negative.")
        if self.aggregation not in ("mean", "max"):
            raise ValueError("aggregation must be 'mean' or 'max'.")

    def evaluate(self, zone_temperature_c: np.ndarray) -> ComfortMetrics:
        temps = np.asarray(zone_temperature_c, dtype=np.float64)
        if temps.ndim != 1:
            raise ValueError("zone_temperature_c must be a 1D array.")

        target = np.asarray(self.target_c, dtype=np.float64)
        if target.ndim == 0:
            target = np.full_like(temps, float(target))
        else:
            target = np.broadcast_to(target, temps.shape)

        abs_dev = np.abs(temps - target)
        excess = np.maximum(abs_dev - self.comfort_band_c, 0.0)

        mean_excess = float(np.mean(excess))
        max_excess = float(np.max(excess))
        cost = mean_excess if self.aggregation == "mean" else max_excess

        return ComfortMetrics(
            cost=cost,
            violated=bool(np.any(excess > 0.0)),
            mean_excess_c=mean_excess,
            max_excess_c=max_excess,
            mean_abs_deviation_c=float(np.mean(abs_dev)),
            max_abs_deviation_c=float(np.max(abs_dev)),
        )
