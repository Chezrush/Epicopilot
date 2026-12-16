from unittest.mock import Mock, call

import pytest

from ia.training.dataset import StickCommand
from ia.training.sticks import FakeStickReader, GamepadStickReader, StickReader


def test_fake_reader_yields_commands_in_order():
    a = StickCommand(0.1, 0.0, 0.0, 0.2)
    b = StickCommand(-0.1, 0.0, 0.0, 0.3)
    r = FakeStickReader([a, b])
    assert r.read() == a
    assert r.read() == b


def test_fake_reader_repeats_last_when_exhausted():
    a = StickCommand(0.1, 0.0, 0.0, 0.2)
    r = FakeStickReader([a])
    assert r.read() == a
    assert r.read() == a


def test_fake_reader_implements_protocol():
    assert isinstance(FakeStickReader([StickCommand(0.0, 0.0, 0.0, 0.0)]), StickReader)


@pytest.mark.parametrize("throttle, expected", [(-1.0, 0.0), (0.0, 0.5), (1.0, 1.0)])
@pytest.mark.parametrize("axis_map", [(0, 1, 3, 2), (2, 3, 0, 1)])
def test_gamepad_maps_axes_and_throttle(monkeypatch, throttle, expected, axis_map):
    pygame = Mock()
    monkeypatch.setattr("ia.training.sticks.pygame", pygame)
    joystick = pygame.joystick.Joystick.return_value
    axes = dict(zip(axis_map, (0.25, -0.75, -1.0, throttle)))
    joystick.get_axis.side_effect = axes.__getitem__

    reader = GamepadStickReader(joystick_index=1, axis_map=axis_map)
    command = reader.read()

    pygame.init.assert_called_once_with()
    pygame.joystick.init.assert_called_once_with()
    pygame.joystick.Joystick.assert_called_once_with(1)
    joystick.init.assert_called_once_with()
    assert command == StickCommand(0.25, -0.75, -1.0, expected)
    assert pygame.mock_calls[-5:] == [
        call.event.pump(),
        *(call.joystick.Joystick().get_axis(index) for index in axis_map),
    ]


def test_gamepad_clamps_out_of_range(monkeypatch):
    pygame = Mock()
    monkeypatch.setattr("ia.training.sticks.pygame", pygame)
    joystick = pygame.joystick.Joystick.return_value
    # axis_map par défaut (0, 1, 3, 2) : roll, pitch, yaw, throttle
    joystick.get_axis.side_effect = {0: 1.5, 1: -1.5, 3: 2.0, 2: -1.2}.__getitem__

    command = GamepadStickReader().read()

    assert command == StickCommand(1.0, -1.0, 1.0, 0.0)


@pytest.mark.hardware
def test_gamepad_reads_one_command():
    command = GamepadStickReader().read()

    assert isinstance(command, StickCommand)
    assert -1.0 <= command.roll <= 1.0
    assert -1.0 <= command.pitch <= 1.0
    assert -1.0 <= command.yaw <= 1.0
    assert 0.0 <= command.throttle <= 1.0
