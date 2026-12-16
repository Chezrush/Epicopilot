import csv
from unittest.mock import Mock

import numpy as np
import pytest

from ia.perception.sources.base import VideoFrame, VideoSource
from ia.training.dataset import StickCommand
from ia.training.recorder import FlightRecorder
from ia.training.sticks import FakeStickReader
from ia.training.storage import SessionWriter

_IMAGE = np.zeros((48, 64, 3), dtype=np.uint8)


class FakeVideoSource(VideoSource):
    def __init__(self, timestamps=None, infinite=False):
        self._timestamps = list(timestamps or [])
        self._infinite = infinite
        self._i = 0

    def open(self) -> None:
        pass

    def read(self) -> VideoFrame | None:
        if self._infinite:
            frame = VideoFrame(image=_IMAGE, timestamp=float(self._i), index=self._i)
            self._i += 1
            return frame
        if self._i >= len(self._timestamps):
            return None
        frame = VideoFrame(image=_IMAGE, timestamp=self._timestamps[self._i], index=self._i)
        self._i += 1
        return frame

    def close(self) -> None:
        pass


def _read_labels(session_dir):
    with open(session_dir / "labels.csv", newline="") as handle:
        return list(csv.reader(handle))


def _sticks(n):
    return FakeStickReader([StickCommand(i / 10, 0.0, 0.0, 0.5) for i in range(n)])


def test_records_all_frames_then_stops(tmp_path):
    source = FakeVideoSource(timestamps=[1.0, 2.0, 3.0])
    writer = SessionWriter(tmp_path, fps=30)
    recorder = FlightRecorder(source, _sticks(3), writer)

    count = recorder.run()

    assert count == 3
    assert len(_read_labels(writer.session_dir)) == 1 + 3  # en-tête + 3 lignes


def test_recorder_stops_at_end_of_stream(tmp_path):
    source = FakeVideoSource(timestamps=[1.0, 2.0])
    writer = SessionWriter(tmp_path, fps=30)
    recorder = FlightRecorder(source, _sticks(2), writer)

    recorder.run()

    assert len(_read_labels(writer.session_dir)) == 1 + 2
    assert (writer.session_dir / "manifest.json").exists()


def test_respects_max_frames(tmp_path):
    source = FakeVideoSource(infinite=True)
    writer = SessionWriter(tmp_path, fps=30)
    recorder = FlightRecorder(source, _sticks(5), writer, max_frames=5)

    count = recorder.run()

    assert count == 5
    assert len(_read_labels(writer.session_dir)) == 1 + 5


def test_label_timestamp_is_frame_timestamp(tmp_path):
    source = FakeVideoSource(timestamps=[123.5])
    writer = SessionWriter(tmp_path, fps=30)
    recorder = FlightRecorder(source, _sticks(1), writer)

    recorder.run()

    rows = _read_labels(writer.session_dir)
    assert rows[1][0] == "123.5"


def test_pairs_each_frame_with_a_stick_read(tmp_path):
    source = FakeVideoSource(timestamps=[1.0, 2.0, 3.0])
    writer = SessionWriter(tmp_path, fps=30)
    recorder = FlightRecorder(source, _sticks(3), writer)

    recorder.run()

    rows = _read_labels(writer.session_dir)
    assert [row[2] for row in rows[1:]] == ["0.0", "0.1", "0.2"]


def test_zero_max_frames_does_not_read_source_or_sticks():
    source = FakeVideoSource()
    source.read = Mock()
    source.close = Mock()
    sticks = Mock()
    writer = Mock()

    assert FlightRecorder(source, sticks, writer, max_frames=0).run() == 0

    source.read.assert_not_called()
    sticks.read.assert_not_called()
    source.close.assert_called_once_with()
    writer.close.assert_called_once_with()


@pytest.mark.parametrize("failure_at", ["open", "read", "sticks", "write"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_closes_resources_on_failure(failure_at, error_type):
    source = FakeVideoSource()
    source.open = Mock()
    source.read = Mock(return_value=VideoFrame(image=_IMAGE, timestamp=123.5, index=7))
    source.close = Mock()
    sticks = Mock()
    writer = Mock()
    failing_method = {
        "open": source.open,
        "read": source.read,
        "sticks": sticks.read,
        "write": writer.write,
    }[failure_at]
    failing_method.side_effect = error_type("interrupted")

    with pytest.raises(error_type, match="interrupted"):
        FlightRecorder(source, sticks, writer).run()

    writer.close.assert_called_once_with()
    if failure_at != "open":
        source.close.assert_called_once_with()
