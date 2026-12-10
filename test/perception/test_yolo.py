import numpy as np
import pytest

from ia.perception.detection import CombinedDetector, YoloDetector, default_weights
from ia.perception.frame import Detection


def test_default_weights_person_uses_pose():
    assert default_weights("person") == "yolo26n-pose.pt"


def test_default_weights_object():
    assert default_weights("car", "s") == "yolo26s.pt"


def test_default_weights_person_size():
    assert default_weights("person", "x") == "yolo26x-pose.pt"


@pytest.mark.parametrize("size", ["xl", "nano", "", "N", "0"])
def test_default_weights_bad_size_raises(size):
    with pytest.raises(ValueError):
        default_weights("person", size)


class FakeDetector:
    def __init__(self, detections):
        self._detections = tuple(detections)

    def detect(self, image_bgr: np.ndarray) -> tuple[Detection, ...]:
        return self._detections


def _det(track_id, class_name="person"):
    return Detection(
        track_id=track_id,
        class_name=class_name,
        confidence=0.9,
        box=(0.0, 0.0, 10.0, 20.0),
    )


def test_combined_strips_secondary_track_ids():
    primary = FakeDetector([_det(1), _det(2)])
    secondary = FakeDetector([_det(7, "car"), _det(8, "car")])
    combined = CombinedDetector(primary, secondary)

    result = combined.detect(np.zeros((48, 64, 3), dtype=np.uint8))

    assert result[0].track_id == 1
    assert result[1].track_id == 2
    assert result[2].class_name == "car"
    assert result[3].class_name == "car"
    assert result[2].track_id is None
    assert result[3].track_id is None
    assert len(result) == 4


def test_combined_implements_detector_protocol():
    from ia.perception.detection import Detector

    combined = CombinedDetector(FakeDetector([]), FakeDetector([]))
    assert isinstance(combined, Detector)


@pytest.mark.slow
def test_detects_people_on_bus():
    from ultralytics.utils import ASSETS

    from ia.perception.device import select_device

    detector = YoloDetector(default_weights("person"), device=select_device())
    image_bgr = _read_bgr(ASSETS / "bus.jpg")

    detector.detect(image_bgr)
    detections = detector.detect(image_bgr)

    persons = [d for d in detections if d.class_name == "person"]
    assert persons, "au moins une personne attendue sur bus.jpg"
    with_id = [d for d in persons if isinstance(d.track_id, int)]
    assert with_id, "au moins une personne avec un track_id entier attendue"
    assert all(d.keypoints is not None and len(d.keypoints) == 17 for d in persons)


def _read_bgr(path):
    import cv2

    image = cv2.imread(str(path))
    assert image is not None, f"image illisible : {path}"
    return image
