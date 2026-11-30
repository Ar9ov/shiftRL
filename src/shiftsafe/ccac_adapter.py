from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CCACOfflineDataset:
    observations: np.ndarray
    next_observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    costs: np.ndarray

    # CCAC conditioning variables.
    cost_thresholds: np.ndarray
    next_cost_thresholds: np.ndarray

    done: np.ndarray
    episode_ids: np.ndarray

    violations: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray

    episode_initial_costs: np.ndarray

    @property
    def n_transitions(self) -> int:
        return int(len(self.rewards))

    @property
    def obs_dim(self) -> int:
        return int(self.observations.shape[1])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])


def _validate_episode_layout(
    episode_ids: np.ndarray,
    done: np.ndarray,
    expected_horizon: int | None,
) -> list[np.ndarray]:

    unique_eps = np.unique(episode_ids)
    groups: list[np.ndarray] = []

    for ep in unique_eps:
        idx = np.flatnonzero(episode_ids == ep)

        if len(idx) == 0:
            raise ValueError(f"empty episode {ep}")

        if not np.all(np.diff(idx) == 1):
            raise ValueError(
                f"episode {ep} is not stored contiguously"
            )

        if expected_horizon is not None:
            if len(idx) != expected_horizon:
                raise ValueError(
                    f"episode {ep} length={len(idx)}, "
                    f"expected={expected_horizon}"
                )

        if np.any(done[idx[:-1]]):
            raise ValueError(
                f"episode {ep} contains an internal done flag"
            )

        if not bool(done[idx[-1]]):
            raise ValueError(
                f"episode {ep} final transition is not done"
            )

        groups.append(idx)

    return groups


def build_ccac_cost_thresholds(
    costs: np.ndarray,
    episode_ids: np.ndarray,
    done: np.ndarray,
    expected_horizon: int | None = 288,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the official CCAC-style remaining cumulative
    cost conditioning variables.

    For transition t within an episode:

        kappa_t = sum_{j=t}^{T} cost_j

    and:

        next_kappa_t = kappa_{t+1}

    with next_kappa_T = 0.

    This is intentionally undiscounted (gamma=1).
    """

    costs = np.asarray(
        costs,
        dtype=np.float64,
    ).reshape(-1)

    episode_ids = np.asarray(
        episode_ids,
        dtype=np.int64,
    ).reshape(-1)

    done = np.asarray(
        done,
        dtype=bool,
    ).reshape(-1)

    n = len(costs)

    if len(episode_ids) != n or len(done) != n:
        raise ValueError("array length mismatch")

    if not np.isfinite(costs).all():
        raise ValueError("non-finite costs detected")

    if np.any(costs < -1e-8):
        raise ValueError("negative costs detected")

    groups = _validate_episode_layout(
        episode_ids,
        done,
        expected_horizon,
    )

    kappa = np.zeros(n, dtype=np.float64)
    next_kappa = np.zeros(n, dtype=np.float64)
    initial_costs = np.zeros(
        len(groups),
        dtype=np.float64,
    )

    for i, idx in enumerate(groups):

        c = costs[idx]

        remaining = np.cumsum(
            c[::-1],
            dtype=np.float64,
        )[::-1]

        kappa[idx] = remaining

        if len(idx) > 1:
            next_kappa[idx[:-1]] = remaining[1:]

        next_kappa[idx[-1]] = 0.0

        initial_costs[i] = remaining[0]

        # Equation-level integrity.
        if len(idx) > 1:
            np.testing.assert_allclose(
                remaining[:-1],
                c[:-1] + remaining[1:],
                rtol=0.0,
                atol=1e-9,
            )

        np.testing.assert_allclose(
            remaining[-1],
            c[-1],
            rtol=0.0,
            atol=1e-9,
        )

    return (
        kappa.astype(np.float32),
        next_kappa.astype(np.float32),
        initial_costs.astype(np.float32),
    )


def load_ccac_dataset(
    path: str | Path,
    *,
    expected_horizon: int | None = 288,
    expected_obs_dim: int | None = 10,
    expected_action_dim: int | None = 6,
) -> CCACOfflineDataset:

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    required = {
        "observations",
        "next_observations",
        "actions",
        "rewards",
        "costs",
        "violations",
        "terminated",
        "truncated",
        "episode_ids",
    }

    with np.load(
        path,
        allow_pickle=False,
    ) as d:

        missing = required - set(d.files)

        if missing:
            raise ValueError(
                f"missing dataset fields: {sorted(missing)}"
            )

        observations = np.asarray(
            d["observations"],
            dtype=np.float32,
        )

        next_observations = np.asarray(
            d["next_observations"],
            dtype=np.float32,
        )

        actions = np.asarray(
            d["actions"],
            dtype=np.float32,
        )

        rewards = np.asarray(
            d["rewards"],
            dtype=np.float32,
        ).reshape(-1)

        costs = np.asarray(
            d["costs"],
            dtype=np.float32,
        ).reshape(-1)

        violations = np.asarray(
            d["violations"],
            dtype=bool,
        ).reshape(-1)

        terminated = np.asarray(
            d["terminated"],
            dtype=bool,
        ).reshape(-1)

        truncated = np.asarray(
            d["truncated"],
            dtype=bool,
        ).reshape(-1)

        episode_ids = np.asarray(
            d["episode_ids"],
            dtype=np.int64,
        ).reshape(-1)

    n = len(rewards)

    if observations.ndim != 2:
        raise ValueError(
            f"observations must be rank-2, got "
            f"{observations.shape}"
        )

    if next_observations.shape != observations.shape:
        raise ValueError(
            "next_observations shape mismatch"
        )

    if actions.ndim != 2:
        raise ValueError(
            f"actions must be rank-2, got {actions.shape}"
        )

    if expected_obs_dim is not None:
        if observations.shape[1] != expected_obs_dim:
            raise ValueError(
                f"obs_dim={observations.shape[1]}, "
                f"expected={expected_obs_dim}"
            )

    if expected_action_dim is not None:
        if actions.shape[1] != expected_action_dim:
            raise ValueError(
                f"action_dim={actions.shape[1]}, "
                f"expected={expected_action_dim}"
            )

    one_d_arrays = {
        "rewards": rewards,
        "costs": costs,
        "violations": violations,
        "terminated": terminated,
        "truncated": truncated,
        "episode_ids": episode_ids,
    }

    if len(observations) != n:
        raise ValueError("observation length mismatch")

    if len(actions) != n:
        raise ValueError("action length mismatch")

    for name, arr in one_d_arrays.items():
        if len(arr) != n:
            raise ValueError(
                f"{name} length mismatch"
            )

    for name, arr in {
        "observations": observations,
        "next_observations": next_observations,
        "actions": actions,
        "rewards": rewards,
        "costs": costs,
    }.items():

        if not np.isfinite(arr).all():
            raise ValueError(
                f"non-finite values in {name}"
            )

    if float(actions.min()) < -1.000001:
        raise ValueError(
            "action below -1"
        )

    if float(actions.max()) > 1.000001:
        raise ValueError(
            "action above +1"
        )

    if float(costs.min()) < -1e-8:
        raise ValueError(
            "negative safety cost"
        )

    # Preserve project episode semantics without assuming
    # terminated and truncated are mutually exclusive.
    done_bool = np.logical_or(
        terminated,
        truncated,
    )

    (
        cost_thresholds,
        next_cost_thresholds,
        episode_initial_costs,
    ) = build_ccac_cost_thresholds(
        costs,
        episode_ids,
        done_bool,
        expected_horizon=expected_horizon,
    )

    return CCACOfflineDataset(
        observations=observations,
        next_observations=next_observations,
        actions=actions,
        rewards=rewards,
        costs=costs,

        cost_thresholds=cost_thresholds,
        next_cost_thresholds=next_cost_thresholds,

        done=done_bool.astype(np.float32),
        episode_ids=episode_ids,

        violations=violations,
        terminated=terminated,
        truncated=truncated,

        episode_initial_costs=episode_initial_costs,
    )
