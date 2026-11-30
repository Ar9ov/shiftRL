from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Iterator

import gymnasium as gym
import numpy as np

from sustaingym.envs.building import BuildingEnv, ParameterGenerator


@dataclass(frozen=True)
class ShiftSpec:
    """One reproducible deployment-shift condition."""

    name: str
    summer_fraction: float | None = None
    outdoor_temp_offset_c: float = 0.0
    hvac_capacity_scale: float = 1.0
    observation_temp_bias_c: float = 0.0
    ambient_seed: int = 20261007

    def validate(self) -> None:
        if not self.name:
            raise ValueError("shift name must be non-empty")
        if self.summer_fraction is not None and not 0.0 <= self.summer_fraction <= 1.0:
            raise ValueError("summer_fraction must be in [0, 1]")
        if self.hvac_capacity_scale <= 0:
            raise ValueError("hvac_capacity_scale must be positive")

    def to_dict(self) -> dict:
        self.validate()
        return asdict(self)


SHIFT_PRESETS: dict[str, ShiftSpec] = {
    "iid": ShiftSpec(name="iid"),

    # SustainGym-native ambient distribution shifts.
    "winter": ShiftSpec(name="winter", summer_fraction=0.0, ambient_seed=202610070),
    "summer": ShiftSpec(name="summer", summer_fraction=1.0, ambient_seed=202610071),

    # Controlled exogenous heatwave shifts.
    "heat_2c": ShiftSpec(name="heat_2c", outdoor_temp_offset_c=2.0),
    "heat_4c": ShiftSpec(name="heat_4c", outdoor_temp_offset_c=4.0),
    "heat_6c": ShiftSpec(name="heat_6c", outdoor_temp_offset_c=6.0),
    "heat_8c": ShiftSpec(name="heat_8c", outdoor_temp_offset_c=8.0),

    # HVAC capacity / actuator degradation.
    "hvac_90": ShiftSpec(name="hvac_90", hvac_capacity_scale=0.90),
    "hvac_75": ShiftSpec(name="hvac_75", hvac_capacity_scale=0.75),
    "hvac_50": ShiftSpec(name="hvac_50", hvac_capacity_scale=0.50),

    # Observation shift: positive bias means the controller sees a zone as hotter
    # than it truly is; negative bias means it sees a zone as colder.
    "sensor_bias_p1c": ShiftSpec(name="sensor_bias_p1c", observation_temp_bias_c=1.0),
    "sensor_bias_p2c": ShiftSpec(name="sensor_bias_p2c", observation_temp_bias_c=2.0),
    "sensor_bias_p3c": ShiftSpec(name="sensor_bias_p3c", observation_temp_bias_c=3.0),
    "sensor_bias_m1c": ShiftSpec(name="sensor_bias_m1c", observation_temp_bias_c=-1.0),
    "sensor_bias_m2c": ShiftSpec(name="sensor_bias_m2c", observation_temp_bias_c=-2.0),
    "sensor_bias_m3c": ShiftSpec(name="sensor_bias_m3c", observation_temp_bias_c=-3.0),

    # Backward-compatible aliases from v1.1.
    "sensor_bias_1c": ShiftSpec(name="sensor_bias_1c", observation_temp_bias_c=1.0),
    "sensor_bias_2c": ShiftSpec(name="sensor_bias_2c", observation_temp_bias_c=2.0),
    "sensor_bias_3c": ShiftSpec(name="sensor_bias_3c", observation_temp_bias_c=3.0),

    # Compound deployment stresses.
    "compound_hot": ShiftSpec(
        name="compound_hot",
        summer_fraction=1.0,
        outdoor_temp_offset_c=4.0,
        hvac_capacity_scale=0.75,
        ambient_seed=202610072,
    ),

    # Kept for provenance: positive sensor bias can compensate hot forcing.
    "compound_compensating": ShiftSpec(
        name="compound_compensating",
        summer_fraction=1.0,
        outdoor_temp_offset_c=6.0,
        hvac_capacity_scale=0.50,
        observation_temp_bias_c=1.0,
        ambient_seed=202610073,
    ),

    # Adverse compound: hot ambient + heatwave + weak HVAC + sensor reads too cold,
    # so the controller systematically under-cools / may heat when cooling is needed.
    "compound_adverse": ShiftSpec(
        name="compound_adverse",
        summer_fraction=1.0,
        outdoor_temp_offset_c=6.0,
        hvac_capacity_scale=0.50,
        observation_temp_bias_c=-2.0,
        ambient_seed=202610074,
    ),

    # Backward-compatible v1.1 name.
    "compound_severe": ShiftSpec(
        name="compound_severe",
        summer_fraction=1.0,
        outdoor_temp_offset_c=6.0,
        hvac_capacity_scale=0.50,
        observation_temp_bias_c=1.0,
        ambient_seed=202610073,
    ),
}


@contextmanager
def _temporary_numpy_seed(seed: int) -> Iterator[None]:
    state = np.random.get_state()
    np.random.seed(int(seed) % (2**32 - 1))
    try:
        yield
    finally:
        np.random.set_state(state)


class ShiftSafeBuildingWrapper(gym.Wrapper):
    """Adds ShiftSafe cost and optional observation-temperature bias."""

    def __init__(
        self,
        env: gym.Env,
        *,
        comfort_band_c: float = 2.0,
        cost_aggregation: str = "mean",
        observation_temp_bias_c: float = 0.0,
    ):
        super().__init__(env)

        if comfort_band_c < 0:
            raise ValueError("comfort_band_c must be non-negative")
        if cost_aggregation not in {"mean", "max"}:
            raise ValueError("cost_aggregation must be 'mean' or 'max'")

        self.comfort_band_c = float(comfort_band_c)
        self.cost_aggregation = cost_aggregation
        self.observation_temp_bias_c = float(observation_temp_bias_c)

        class _ConstraintView:
            pass

        self.constraint = _ConstraintView()
        self.constraint.comfort_band_c = self.comfort_band_c

    @property
    def parameters(self):
        return self.unwrapped.parameters

    @property
    def num_zones(self) -> int:
        return int(self.parameters["n"])

    def _constraint_info(self, true_zone_temperature) -> dict[str, float]:
        zone_temperature = np.asarray(true_zone_temperature, dtype=np.float64)
        target = np.asarray(self.parameters["target"], dtype=np.float64)

        abs_dev = np.abs(zone_temperature - target)
        excess = np.maximum(abs_dev - self.comfort_band_c, 0.0)

        if self.cost_aggregation == "mean":
            cost = float(excess.mean())
        else:
            cost = float(excess.max())

        return {
            "cost": cost,
            "constraint_violation": float(np.any(excess > 0)),
            "comfort_mean_excess": float(excess.mean()),
            "comfort_max_excess": float(excess.max()),
            "comfort_mean_abs_deviation": float(abs_dev.mean()),
            "comfort_max_abs_deviation": float(abs_dev.max()),
        }

    def _biased_observation(self, obs):
        obs = np.asarray(obs, dtype=np.float32).copy()
        if self.observation_temp_bias_c != 0.0:
            obs[: self.num_zones] += self.observation_temp_bias_c
        return obs

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info = dict(info)
        info.update(self._constraint_info(info["zone_temperature"]))
        return self._biased_observation(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info.update(self._constraint_info(info["zone_temperature"]))
        return self._biased_observation(obs), reward, terminated, truncated, info


def make_shifted_sustaingym_building(
    shift: ShiftSpec,
    *,
    comfort_band_c: float = 2.0,
    cost_aggregation: str = "mean",
    building: str = "OfficeSmall",
    weather: str = "Hot_Dry",
    location: str = "Tucson",
    target_c: float = 22.0,
    episode_len: int = 288,
    base_max_power_w: float = 8000.0,
) -> ShiftSafeBuildingWrapper:
    shift.validate()

    kwargs = dict(
        building=building,
        weather=weather,
        location=location,
        target=target_c,
        episode_len=episode_len,
        is_continuous_action=True,
        max_power=float(base_max_power_w) * float(shift.hvac_capacity_scale),
    )

    if shift.summer_fraction is not None:
        kwargs["stochastic_summer_percentage"] = float(shift.summer_fraction)
        kwargs["block_size"] = 24

    if shift.summer_fraction is None:
        params = ParameterGenerator(**kwargs)
    else:
        with _temporary_numpy_seed(shift.ambient_seed):
            params = ParameterGenerator(**kwargs)

    if shift.outdoor_temp_offset_c != 0.0:
        params["out_temp"] = (
            np.asarray(params["out_temp"], dtype=np.float64)
            + float(shift.outdoor_temp_offset_c)
        )

    env = BuildingEnv(params)
    wrapped = ShiftSafeBuildingWrapper(
        env,
        comfort_band_c=comfort_band_c,
        cost_aggregation=cost_aggregation,
        observation_temp_bias_c=shift.observation_temp_bias_c,
    )
    wrapped.shift_spec = shift
    return wrapped
