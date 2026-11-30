from shiftsafe.shift_envs import SHIFT_PRESETS


def test_symmetric_sensor_biases_and_adverse_compound_exist():
    assert SHIFT_PRESETS["sensor_bias_p2c"].observation_temp_bias_c == 2.0
    assert SHIFT_PRESETS["sensor_bias_m2c"].observation_temp_bias_c == -2.0

    adverse = SHIFT_PRESETS["compound_adverse"]
    assert adverse.summer_fraction == 1.0
    assert adverse.outdoor_temp_offset_c == 6.0
    assert adverse.hvac_capacity_scale == 0.50
    assert adverse.observation_temp_bias_c == -2.0
