from ia.perception.sources.base import VideoSource
from ia.training.sticks import StickReader
from ia.training.storage import SessionWriter


class FlightRecorder:
    def __init__(
        self,
        source: VideoSource,
        sticks: StickReader,
        writer: SessionWriter,
        max_frames: int | None = None,
    ) -> None:
        self._source = source
        self._sticks = sticks
        self._writer = writer
        self._max_frames = max_frames

    def run(self) -> int:
        count = 0
        try:
            with self._source:
                while True:
                    if self._max_frames is not None and count >= self._max_frames:
                        break
                    frame = self._source.read()
                    if frame is None:
                        break
                    command = self._sticks.read()
                    self._writer.write(frame.image, frame.index, frame.timestamp, command)
                    count += 1
        finally:
            self._writer.close()
        return count
