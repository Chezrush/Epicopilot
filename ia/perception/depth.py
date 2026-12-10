from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


@runtime_checkable
class DepthModel(Protocol):
    def proximity(self, image_bgr: np.ndarray) -> np.ndarray: ...


class DepthEstimator:
    """La proximité est relative à l'image (normalisée min-max par image), pas métrique :
    on ne peut pas comparer deux images entre elles, seulement les zones d'une même image."""

    def __init__(self, device: str, model_id: str = DEPTH_MODEL_ID) -> None:
        if model_id != DEPTH_MODEL_ID:
            raise ValueError(
                f"Seul {DEPTH_MODEL_ID} est autorisé (licence Apache-2.0). "
                f"Les tailles Base, Large et Giant sont en CC-BY-NC-4.0 et interdites. "
                f"Reçu : {model_id}."
            )

        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._torch = torch
        self._device = device
        self._processor = AutoImageProcessor.from_pretrained(model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

    def proximity(self, image_bgr: np.ndarray) -> np.ndarray:
        import cv2

        torch = self._torch
        height, width = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        inputs = self._processor(images=image_rgb, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            predicted_depth = self._model(**inputs).predicted_depth

        resized = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(height, width),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth = resized.detach().cpu().numpy().astype(np.float32)
        return _normalize_min_max(depth)


def _normalize_min_max(depth: np.ndarray) -> np.ndarray:
    low = float(depth.min())
    high = float(depth.max())
    if high <= low:
        return np.zeros_like(depth, dtype=np.float32)
    return ((depth - low) / (high - low)).astype(np.float32)
