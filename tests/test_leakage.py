import pytest

from machinaiq.features.leakage import LeakageError, assert_no_leakage, forbidden


@pytest.mark.parametrize(
    "col",
    [
        "wear",
        "cumulated_tool_contact_time",
        "run",
        "layer",
        "machine",
        "tool",
        "tool_batch",
        "tool_position_x__mean",
        "time_machine__duration",
    ],
)
def test_forbidden_columns(col):
    assert forbidden(col)


@pytest.mark.parametrize(
    "col", ["force_sensor_x__rms", "torque_spindle__std", "position_control_deviation_axis_y__rms"]
)
def test_signal_features_allowed(col):
    assert not forbidden(col)


def test_assert_no_leakage_names_the_offenders():
    with pytest.raises(LeakageError, match="cumulated_tool_contact_time"):
        assert_no_leakage(["force_sensor_x__rms", "cumulated_tool_contact_time"])
    assert_no_leakage(["force_sensor_x__rms", "torque_spindle__rms"])
