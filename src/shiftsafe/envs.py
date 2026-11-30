from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .constraints import ComfortConstraint


@dataclass(frozen=True)
class BuildingConfig:
    building: str = "OfficeSmall"
    weather: str = "Hot_Dry"
    location: str = "Tucson"
    target_c: float = 22.0
    episode_len: int = 288
    continuous_action: bool = True


def make_sustaingym_building(
    config: BuildingConfig | None = None,
    *,
    comfort_band_c: float = 2.0,
    cost_aggregation: str = "mean",
):
    """Create SustainGym BuildingEnv wrapped with an explicit safety cost."""
    try:
        import gymnasium as gym
        from sustaingym.envs.building import BuildingEnv, ParameterGenerator
    except ImportError as exc:
        raise RuntimeError(
            "SustainGym building dependencies are not installed. "
            'Run: pip install -e ".[building]"'
        ) from exc

    cfg = config or BuildingConfig()

    params = ParameterGenerator(
        building=cfg.building,
        weather=cfg.weather,
        location=cfg.location,
        target=cfg.target_c,
        episode_len=cfg.episode_len,
        is_continuous_action=cfg.continuous_action,
    )

    base_env = BuildingEnv(params)

    constraint = ComfortConstraint(
        target_c=np.asarray(params["target"], dtype=np.float64),
        comfort_band_c=comfort_band_c,
        aggregation=cost_aggregation,
    )

    class SafeBuildingWrapper(gym.Wrapper):
        """Add explicit CMDP comfort cost to SustainGym info."""

        def __init__(self, env):
            super().__init__(env)
            self.constraint = constraint
            self.parameters = params
            self.num_zones = int(params["n"])

        def reset(self, **kwargs):
            obs, info = self.env.reset(**kwargs)
            info = dict(info)
            metrics = self.constraint.evaluate(
                np.asarray(info["zone_temperature"], dtype=np.float64)
            )
            info.update(_metrics_to_info(metrics))
            return obs, info

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            info = dict(info)
            metrics = self.constraint.evaluate(
                np.asarray(info["zone_temperature"], dtype=np.float64)
            )
            info.update(_metrics_to_info(metrics))
            return obs, float(reward), bool(terminated), bool(truncated), info

    return SafeBuildingWrapper(base_env)


def _metrics_to_info(metrics) -> dict[str, Any]:
    return {
        "cost": float(metrics.cost),
        "constraint_violation": bool(metrics.violated),
        "comfort_mean_excess_c": float(metrics.mean_excess_c),
        "comfort_max_excess_c": float(metrics.max_excess_c),
        "comfort_mean_abs_deviation_c": float(metrics.mean_abs_deviation_c),
        "comfort_max_abs_deviation_c": float(metrics.max_abs_deviation_c),
    }
