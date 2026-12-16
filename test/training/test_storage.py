import csv
import json

import numpy as np
import pytest

from ia.training.dataset import StickCommand
from ia.training.storage import SessionWriter


@pytest.fixture
def image():
    return np.zeros((48, 64, 3), dtype=np.uint8)


def test_creates_session_dir_and_frames(tmp_path, image):
    w = SessionWriter(tmp_path, fps=30)
    w.write(image, index=0, timestamp=1.0, command=StickCommand(0.1, 0.0, 0.0, 0.5))
    assert (w.session_dir / "frames" / "000000.jpg").exists()


def test_labels_csv_has_header_and_row(tmp_path, image):
    w = SessionWriter(tmp_path, fps=30)
    w.write(image, index=0, timestamp=2.5, command=StickCommand(0.1, -0.2, 0.3, 0.4))
    with open(w.session_dir / "labels.csv", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["timestamp", "index", "roll", "pitch", "yaw", "throttle", "frame"]
    assert rows[1] == ["2.5", "0", "0.1", "-0.2", "0.3", "0.4", "frames/000000.jpg"]


def test_rows_are_flushed_per_write(tmp_path, image):
    w = SessionWriter(tmp_path, fps=30)
    w.write(image, index=0, timestamp=1.0, command=StickCommand(0.0, 0.0, 0.0, 0.0))
    with open(w.session_dir / "labels.csv", newline="") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 2  # en-tête + la ligne, sans close()


def test_two_sessions_do_not_collide(tmp_path, image):
    w1 = SessionWriter(tmp_path, fps=30)
    w2 = SessionWriter(tmp_path, fps=30)
    assert w1.session_dir != w2.session_dir


def test_close_writes_manifest(tmp_path, image):
    w = SessionWriter(tmp_path, fps=30, convention={"roll": [-1, 1]})
    w.write(image, index=0, timestamp=1.0, command=StickCommand(0.0, 0.0, 0.0, 0.0))
    w.close()
    manifest = json.loads((w.session_dir / "manifest.json").read_text())
    assert manifest["fps"] == 30
    assert manifest["frame_count"] == 1
    assert manifest["convention"] == {"roll": [-1, 1]}
    assert "created_at" in manifest


def test_write_raises_if_image_not_saved(tmp_path, image, monkeypatch):
    w = SessionWriter(tmp_path, fps=30)
    monkeypatch.setattr("ia.training.storage.cv2.imwrite", lambda *a, **k: False)
    with pytest.raises(OSError, match="000000.jpg"):
        w.write(image, index=0, timestamp=1.0, command=StickCommand(0.0, 0.0, 0.0, 0.0))
    # pas de ligne orpheline dans le CSV
    with open(w.session_dir / "labels.csv", newline="") as handle:
        assert len(list(csv.reader(handle))) == 1  # en-tête seul
