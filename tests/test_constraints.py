import numpy as np
import pytest

from shiftsafe.constraints import ComfortConstraint


def test_no_violation_inside_band():
    c = ComfortConstraint(target_c=22.0, comfort_band_c=2.0)
    m = c.evaluate(np.array([20.0, 21.0, 22.0, 23.0, 24.0]))
    assert m.cost == pytest.approx(0.0)
    assert m.violated is False


def test_mean_excess_cost():
    c = ComfortConstraint(target_c=22.0, comfort_band_c=2.0, aggregation="mean")
    m = c.evaluate(np.array([19.0, 22.0, 26.0]))
    assert m.cost == pytest.approx(1.0)
    assert m.mean_excess_c == pytest.approx(1.0)
    assert m.max_excess_c == pytest.approx(2.0)
    assert m.violated is True


def test_vector_target():
    c = ComfortConstraint(
        target_c=np.array([21.0, 23.0]),
        comfort_band_c=1.0,
        aggregation="max",
    )
    m = c.evaluate(np.array([19.5, 25.5]))
    assert m.cost == pytest.approx(1.5)
