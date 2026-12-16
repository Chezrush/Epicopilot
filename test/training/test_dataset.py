import dataclasses

import pytest

from ia.training.dataset import StickCommand


def test_valid_command_keeps_values():
    c = StickCommand(roll=0.5, pitch=-0.5, yaw=0.0, throttle=0.3)
    assert c.as_row() == (0.5, -0.5, 0.0, 0.3)


def test_is_immutable():
    c = StickCommand(0.0, 0.0, 0.0, 0.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.roll = 1.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("roll", 1.5),
        ("pitch", -1.5),
        ("yaw", 2.0),
        ("throttle", 1.5),
        ("throttle", -0.1),
    ],
)
def test_stick_out_of_range_raises(field, value):
    kwargs = {"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "throttle": 0.0, field: value}
    with pytest.raises(ValueError, match=field):
        StickCommand(**kwargs)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_stick_non_finite_raises(value):
    with pytest.raises(ValueError):
        StickCommand(roll=value, pitch=0.0, yaw=0.0, throttle=0.0)
