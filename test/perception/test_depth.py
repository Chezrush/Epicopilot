import numpy as np
import pytest

from ia.perception.depth import DEPTH_MODEL_ID, DepthEstimator


def test_model_id_is_small():
    assert DEPTH_MODEL_ID == "depth-anything/Depth-Anything-V2-Small-hf"


@pytest.mark.parametrize(
    "model_id",
    [
        "depth-anything/Depth-Anything-V2-Base-hf",
        "depth-anything/Depth-Anything-V2-Large-hf",
        "depth-anything/Depth-Anything-V2-Giant-hf",
    ],
)
def test_refuses_non_small_model(model_id):
    with pytest.raises(ValueError, match="licence"):
        DepthEstimator("cpu", model_id)


@pytest.mark.slow
def test_proximity_shape_and_range():
    import cv2
    from ultralytics.utils import ASSETS

    from ia.perception.device import select_device

    image_bgr = cv2.imread(str(ASSETS / "bus.jpg"))
    assert image_bgr is not None
    height, width = image_bgr.shape[:2]

    estimator = DepthEstimator(select_device())
    proximity = estimator.proximity(image_bgr)

    assert proximity.shape == (height, width)
    assert proximity.dtype == np.float32
    assert proximity.min() >= 0.0
    assert proximity.max() <= 1.0
