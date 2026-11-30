import numpy as np

from shiftsafe.datasets import DatasetBuilder


def test_builder_shapes():
    b = DatasetBuilder()
    for i in range(3):
        b.append(
            observation=np.array([i, i + 1], dtype=np.float32),
            action=np.array([0.1], dtype=np.float32),
            reward=-1.0,
            cost=0.2,
            violation=True,
            next_observation=np.array([i + 1, i + 2], dtype=np.float32),
            terminated=(i == 2),
            truncated=False,
            episode_id=0,
        )

    ds = b.build()
    assert ds.observations.shape == (3, 2)
    assert ds.actions.shape == (3, 1)
    assert ds.costs.shape == (3,)
    assert ds.violations.dtype == np.bool_
