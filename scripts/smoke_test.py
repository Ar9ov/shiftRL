from __future__ import annotations

import numpy as np

from shiftsafe.envs import BuildingConfig, make_sustaingym_building


def main() -> None:
    env = make_sustaingym_building(
        BuildingConfig(),
        comfort_band_c=2.0,
        cost_aggregation="mean",
    )

    obs, info = env.reset(seed=0)
    env.action_space.seed(0)
    total_reward = 0.0
    total_cost = 0.0
    violations = 0
    steps = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        total_cost += float(info["cost"])
        violations += int(info["constraint_violation"])
        steps += 1

    print("=" * 64)
    print("ShiftSafe-Energy :: SustainGym smoke test")
    print("=" * 64)
    print(f"steps                 : {steps}")
    print(f"observation shape     : {env.observation_space.shape}")
    print(f"action shape          : {env.action_space.shape}")
    print(f"episode return        : {total_reward:.6f}")
    print(f"cumulative cost       : {total_cost:.6f}")
    print(f"violation rate        : {violations / max(steps, 1):.6f}")
    print("final zone temperature:", np.asarray(info["zone_temperature"]).round(3).tolist())

    if steps != 288:
        raise RuntimeError(f"Expected 288 steps, got {steps}.")

    env.close()


if __name__ == "__main__":
    main()
