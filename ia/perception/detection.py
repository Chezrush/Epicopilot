from __future__ import annotations

from dataclasses import replace
from typing import Protocol, runtime_checkable

import numpy as np

from ia.perception.frame import Detection, Keypoint

_VALID_SIZES = ("n", "s", "m", "l", "x")


@runtime_checkable
class Detector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> tuple[Detection, ...]: ...


def default_weights(target_class: str, size: str = "n") -> str:
    if size not in _VALID_SIZES:
        raise ValueError(f"size doit être parmi {_VALID_SIZES}, reçu {size!r}.")
    if target_class == "person":
        return f"yolo26{size}-pose.pt"
    return f"yolo26{size}.pt"


class YoloDetector:
    def __init__(
        self,
        weights: str,
        device: str,
        conf: float = 0.25,
        tracker: str = "bytetrack.yaml",
    ) -> None:
        from ultralytics import YOLO

        self._model = YOLO(weights)
        self._device = device
        self._conf = conf
        self._tracker = tracker

    def detect(self, image_bgr: np.ndarray) -> tuple[Detection, ...]:
        results = self._model.track(
            image_bgr,
            persist=True,
            tracker=self._tracker,
            device=self._device,
            conf=self._conf,
            verbose=False,
        )
        if not results:
            return ()
        return _results_to_detections(results[0])


def _results_to_detections(result) -> tuple[Detection, ...]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return ()

    names = result.names
    xyxy = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

    all_keypoints = _extract_keypoints(result)

    detections = []
    for i in range(len(boxes)):
        x1, y1, x2, y2 = (float(v) for v in xyxy[i])
        detections.append(
            Detection(
                track_id=int(ids[i]) if ids is not None else None,
                class_name=names[classes[i]],
                confidence=float(confidences[i]),
                box=(x1, y1, x2, y2),
                keypoints=all_keypoints[i] if all_keypoints is not None else None,
            )
        )
    return tuple(detections)


def _extract_keypoints(result) -> list[tuple[Keypoint, ...]] | None:
    keypoints = getattr(result, "keypoints", None)
    if keypoints is None or keypoints.data is None:
        return None
    data = keypoints.data.cpu().numpy()
    return [tuple((float(x), float(y), float(c)) for x, y, c in person) for person in data]


class CombinedDetector:
    def __init__(self, primary: Detector, secondary: Detector) -> None:
        self._primary = primary
        self._secondary = secondary

    def detect(self, image_bgr: np.ndarray) -> tuple[Detection, ...]:
        primary = self._primary.detect(image_bgr)
        secondary = tuple(replace(d, track_id=None) for d in self._secondary.detect(image_bgr))
        return primary + secondary
