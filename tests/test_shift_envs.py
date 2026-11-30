import numpy as np
import pytest

from shiftsafe.shift_envs import SHIFT_PRESETS, ShiftSpec
from shiftsafe.splits import evenly_spaced_subset


def test_shift_presets_validate_and_have_matching_names():
    assert "iid" in SHIFT_PRESETS
    assert "sensor_bias_3c" in SHIFT_PRESETS
    assert "compound_severe" in SHIFT_PRESETS

    for key, spec in SHIFT_PRESETS.items():
        assert key == spec.name
        spec.validate()


def test_invalid_shift_specs_fail():
    with pytest.raises(ValueError):
        ShiftSpec(name="bad", summer_fraction=1.1).validate()

    with pytest.raises(ValueError):
        ShiftSpec(name="bad", hvac_capacity_scale=0.0).validate()


def test_evenly_spaced_subset_covers_range():
    values = list(range(0, 100, 2))
    sub = evenly_spaced_subset(values, 4)
    assert len(sub) == 4
    assert sub[0] == values[0]
    assert sub[-1] == values[-1]
    assert sub != values[:4]
