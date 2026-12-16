from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ia.training.dataset import StickCommand

_HEADER = ("timestamp", "index", "roll", "pitch", "yaw", "throttle", "frame")


class SessionWriter:
    def __init__(self, root: str | Path, fps: int, convention: dict | None = None) -> None:
        self._fps = fps
        self._convention = convention or {}
        self._frame_count = 0
        self._created_at = datetime.now()

        self._session_dir = self._make_session_dir(Path(root), self._created_at)
        (self._session_dir / "frames").mkdir(parents=True)

        self._labels_path = self._session_dir / "labels.csv"
        with open(self._labels_path, "w", newline="") as handle:
            csv.writer(handle).writerow(_HEADER)

    @staticmethod
    def _make_session_dir(root: Path, now: datetime) -> Path:
        base = now.strftime("%Y%m%d_%H%M%S")
        name = base
        suffix = 1
        while (root / name).exists():
            name = f"{base}_{suffix}"
            suffix += 1
        return root / name

    @property
    def session_dir(self) -> Path:
        return self._session_dir

    def write(
        self, image_bgr: np.ndarray, index: int, timestamp: float, command: StickCommand
    ) -> None:
        frame_rel = f"frames/{index:06d}.jpg"
        if not cv2.imwrite(str(self._session_dir / frame_rel), image_bgr):
            raise OSError(f"Échec d'écriture de l'image {frame_rel}.")
        roll, pitch, yaw, throttle = command.as_row()
        with open(self._labels_path, "a", newline="") as handle:
            csv.writer(handle).writerow((timestamp, index, roll, pitch, yaw, throttle, frame_rel))
        self._frame_count += 1

    def close(self) -> None:
        manifest = {
            "fps": self._fps,
            "convention": self._convention,
            "frame_count": self._frame_count,
            "created_at": self._created_at.isoformat(),
        }
        (self._session_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
