from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import pygame

from ia.training.dataset import StickCommand


@runtime_checkable
class StickReader(Protocol):
    def read(self) -> StickCommand: ...


class FakeStickReader:
    def __init__(self, commands: Sequence[StickCommand]) -> None:
        if not commands:
            raise ValueError("commands ne doit pas être vide.")
        self._commands = tuple(commands)
        self._cursor = 0

    def read(self) -> StickCommand:
        command = self._commands[self._cursor]
        if self._cursor < len(self._commands) - 1:
            self._cursor += 1
        return command


class GamepadStickReader:
    def __init__(
        self,
        joystick_index: int = 0,
        axis_map: tuple[int, int, int, int] = (0, 1, 3, 2),
    ) -> None:
        pygame.init()
        pygame.joystick.init()
        self._joystick = pygame.joystick.Joystick(joystick_index)
        self._joystick.init()
        self._axis_map = axis_map

    def read(self) -> StickCommand:
        pygame.event.pump()
        roll, pitch, yaw, throttle = (
            _clamp(self._joystick.get_axis(index)) for index in self._axis_map
        )
        return StickCommand(roll, pitch, yaw, (throttle + 1) / 2)


def _clamp(value: float) -> float:
    return max(-1.0, min(1.0, value))
