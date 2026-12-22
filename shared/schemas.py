from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class FaceDetection:
    """Contract representing a single detected face and its cropped RGB ROI."""

    bbox: tuple[int, int, int, int]
    crop_rgb: np.ndarray
    confidence: float


@dataclass
class EmotionPrediction:
    """Contract representing an emotion classification output."""

    label: str
    confidence: float
    probabilities: dict[str, float]
