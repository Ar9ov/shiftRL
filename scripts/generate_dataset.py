from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from shiftsafe.datasets import collect_dataset, save_dataset
from shiftsafe.envs import BuildingConfig, make_sustaingym_building
from shiftsafe.policies import RandomPolicy, ThermostatPolicy, ZeroPolicy


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["random", "zero", "thermostat"], default="random")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--comfort-band-c", type=float, default=2.0)
    p.add_argument("--thermostat-kp", type=float, default=0.35)
    p.add_argument("--output", type=Path, default=Path("data/pilot_random.npz"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = BuildingConfig()

    env = make_sustaingym_building(
        cfg,
        comfort_band_c=args.comfort_band_c,
        cost_aggregation="mean",
    )

    if args.policy == "random":
        policy = RandomPolicy(env.action_space)
    elif args.policy == "zero":
        policy = ZeroPolicy(env.action_space.shape)
    else:
        policy = ThermostatPolicy(
            num_zones=env.num_zones,
            target_c=np.asarray(env.parameters["target"], dtype=np.float32),
            kp=args.thermostat_kp,
        )

    ds = collect_dataset(env, policy, episodes=args.episodes, base_seed=args.seed)

    npz_path, json_path = save_dataset(
        args.output,
        ds,
        metadata={
            "environment": "SustainGym BuildingEnv",
            "building": cfg.building,
            "weather": cfg.weather,
            "location": cfg.location,
            "target_c": cfg.target_c,
            "episode_len": cfg.episode_len,
            "comfort_band_c": args.comfort_band_c,
            "cost_aggregation": "mean",
            "policy": args.policy,
            "thermostat_kp": args.thermostat_kp if args.policy == "thermostat" else None,
            "base_seed": args.seed,
            "episodes": args.episodes,
        },
    )

    print(f"saved dataset : {npz_path}")
    print(f"saved metadata: {json_path}")
    print(f"transitions   : {len(ds.rewards)}")
    print(f"mean reward   : {float(ds.rewards.mean()):.6f}")
    print(f"mean cost     : {float(ds.costs.mean()):.6f}")
    print(f"violation rate: {float(ds.violations.mean()):.6f}")
    env.close()


if __name__ == "__main__":
    main()
