from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from shiftsafe.envs import BuildingConfig, make_sustaingym_building
from shiftsafe.evaluation import evaluate_policy_episode, summarize_episode_metrics
from shiftsafe.policies import RandomPolicy, ThermostatPolicy, ZeroPolicy


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluation Protocol v1: full-year policy comparison and thermostat sweep."
    )
    p.add_argument("--num-days", type=int, default=24)
    p.add_argument(
        "--kps",
        type=float,
        nargs="+",
        default=[0.10, 0.20, 0.35, 0.50, 0.75, 1.00],
    )
    p.add_argument("--comfort-band-c", type=float, default=2.0)
    p.add_argument("--output-dir", type=Path, default=Path("results/eval_v1"))
    return p.parse_args()


def year_spanning_seeds(num_days: int) -> list[int]:
    if not 2 <= num_days <= 365:
        raise ValueError("--num-days must be between 2 and 365.")
    return np.unique(np.rint(np.linspace(0, 364, num_days)).astype(int)).tolist()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_env(comfort_band_c: float):
    return make_sustaingym_building(
        BuildingConfig(
            building="OfficeSmall",
            weather="Hot_Dry",
            location="Tucson",
            target_c=22.0,
            episode_len=288,
            continuous_action=True,
        ),
        comfort_band_c=comfort_band_c,
        cost_aggregation="mean",
    )


def main() -> None:
    args = parse_args()
    seeds = year_spanning_seeds(args.num_days)

    print("Evaluation seeds:", seeds)
    print("Number of days :", len(seeds))

    all_episode_rows = []
    all_summary_rows = []

    policy_specs = [
        ("random", None),
        ("zero", None),
        *[(f"thermostat_kp_{kp:.2f}", kp) for kp in args.kps],
    ]

    for policy_name, kp in policy_specs:
        env = make_env(args.comfort_band_c)

        if policy_name == "random":
            policy = RandomPolicy(env.action_space)
        elif policy_name == "zero":
            policy = ZeroPolicy(env.action_space.shape)
        else:
            policy = ThermostatPolicy(
                num_zones=env.num_zones,
                target_c=np.asarray(env.parameters["target"], dtype=np.float32),
                kp=float(kp),
            )

        metrics = []
        for seed in seeds:
            m = evaluate_policy_episode(
                env,
                policy,
                seed=seed,
                policy_name=policy_name,
            )
            metrics.append(m)
            all_episode_rows.append(m.to_dict())

        summary = summarize_episode_metrics(metrics)
        all_summary_rows.append(summary)

        print(
            f"{policy_name:20s} "
            f"reward={summary['reward_mean_mean']:9.4f}  "
            f"cost={summary['cost_mean_mean']:7.4f}  "
            f"CVaR95={summary['cost_cvar95_mean']:7.4f}  "
            f"zone-frac={summary['mean_zone_violation_fraction_mean']:7.4f}  "
            f"any-zone={summary['any_zone_violation_rate_mean']:7.4f}  "
            f"|a|={summary['mean_abs_action_mean']:7.4f}"
        )

        env.close()

    episode_path = args.output_dir / "episode_metrics.csv"
    summary_path = args.output_dir / "summary.csv"

    write_csv(episode_path, all_episode_rows)
    write_csv(summary_path, all_summary_rows)

    print()
    print("Saved:", episode_path)
    print("Saved:", summary_path)


if __name__ == "__main__":
    main()
