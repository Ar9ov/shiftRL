import numpy as np
import pytest

from shiftsafe.evaluation import _cvar, summarize_episode_metrics, EpisodeMetrics


def test_cvar95_tail_mean():
    x = np.arange(1, 101, dtype=float)
    result = _cvar(x, 0.95)
    assert result == pytest.approx(np.mean([96, 97, 98, 99, 100]))


def test_summary_single_policy():
    rows = [
        EpisodeMetrics(
            policy="p",
            seed=0,
            steps=10,
            return_sum=-10,
            reward_mean=-1,
            cost_mean=1,
            cost_max=2,
            cost_p95=2,
            cost_cvar95=2,
            any_zone_violation_rate=0.5,
            mean_zone_violation_fraction=0.2,
            mean_abs_action=0.3,
            mean_l2_action=0.4,
        ),
        EpisodeMetrics(
            policy="p",
            seed=1,
            steps=10,
            return_sum=-20,
            reward_mean=-2,
            cost_mean=3,
            cost_max=4,
            cost_p95=4,
            cost_cvar95=4,
            any_zone_violation_rate=0.7,
            mean_zone_violation_fraction=0.4,
            mean_abs_action=0.5,
            mean_l2_action=0.6,
        ),
    ]
    s = summarize_episode_metrics(rows)
    assert s["episodes"] == 2
    assert s["cost_mean_mean"] == pytest.approx(2.0)
    assert s["mean_abs_action_mean"] == pytest.approx(0.4)
