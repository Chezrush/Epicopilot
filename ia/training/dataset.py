import math
from dataclasses import dataclass

_SIGNED = ("roll", "pitch", "yaw")


@dataclass(frozen=True)
class StickCommand:
    roll: float
    pitch: float
    yaw: float
    throttle: float

    def __post_init__(self) -> None:
        for name in ("roll", "pitch", "yaw", "throttle"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} doit être fini, reçu {value}.")
        for name in _SIGNED:
            value = getattr(self, name)
            if not -1.0 <= value <= 1.0:
                raise ValueError(f"{name} doit être dans [-1, 1], reçu {value}.")
        if not 0.0 <= self.throttle <= 1.0:
            raise ValueError(f"throttle doit être dans [0, 1], reçu {self.throttle}.")

    def as_row(self) -> tuple[float, float, float, float]:
        return (self.roll, self.pitch, self.yaw, self.throttle)
