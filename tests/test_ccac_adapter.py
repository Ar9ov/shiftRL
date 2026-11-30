from pathlib import Path

import numpy as np
import pytest

from shiftsafe.ccac_adapter import (
    build_ccac_cost_thresholds,
    load_ccac_dataset,
)


def test_ccac_kappa_equation():

    costs = np.array(
        [0.1, 0.2, 0.0, 0.3],
        dtype=np.float32,
    )

    episode_ids = np.zeros(
        4,
        dtype=np.int64,
    )

    done = np.array(
        [False, False, False, True]
    )

    kappa, next_kappa, initial = (
        build_ccac_cost_thresholds(
            costs,
            episode_ids,
            done,
            expected_horizon=4,
        )
    )

    np.testing.assert_allclose(
        kappa,
        [0.6, 0.5, 0.3, 0.3],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        next_kappa,
        [0.5, 0.3, 0.3, 0.0],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        initial,
        [0.6],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "quality",
    ["low", "medium", "high"],
)
def test_real_offline_v1_ccac_adapter(quality):

    path = Path(
        f"data/offline_v1/{quality}.npz"
    )

    if not path.exists():
        pytest.skip(
            f"{path} not available"
        )

    ds = load_ccac_dataset(path)

    assert ds.n_transitions == 73728
    assert ds.obs_dim == 10
    assert ds.action_dim == 6

    assert ds.observations.shape == (
        73728,
        10,
    )

    assert ds.next_observations.shape == (
        73728,
        10,
    )

    assert ds.actions.shape == (
        73728,
        6,
    )

    assert ds.cost_thresholds.shape == (
        73728,
    )

    assert ds.next_cost_thresholds.shape == (
        73728,
    )

    assert ds.done.shape == (
        73728,
    )

    assert int(ds.done.sum()) == 256

    assert len(
        np.unique(ds.episode_ids)
    ) == 256

    assert len(ds.episode_initial_costs) == 256

    assert np.all(
        ds.cost_thresholds >= -1e-7
    )

    assert np.all(
        ds.next_cost_thresholds >= -1e-7
    )

    # Each episode starts at its exact cumulative cost.
    for i, ep in enumerate(
        np.unique(ds.episode_ids)
    ):

        idx = np.flatnonzero(
            ds.episode_ids == ep
        )

        np.testing.assert_allclose(
            ds.cost_thresholds[idx[0]],
            ds.costs[idx].sum(),
            rtol=1e-5,
            atol=1e-4,
        )

        np.testing.assert_allclose(
            ds.next_cost_thresholds[idx[-1]],
            0.0,
            rtol=0,
            atol=1e-7,
        )


def test_internal_done_is_rejected():

    costs = np.array(
        [0.1, 0.2, 0.3],
        dtype=np.float32,
    )

    episode_ids = np.zeros(
        3,
        dtype=np.int64,
    )

    done = np.array(
        [False, True, True]
    )

    with pytest.raises(
        ValueError,
        match="internal done",
    ):
        build_ccac_cost_thresholds(
            costs,
            episode_ids,
            done,
            expected_horizon=3,
        )
