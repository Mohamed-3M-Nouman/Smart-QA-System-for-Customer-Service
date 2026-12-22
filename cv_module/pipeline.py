from __future__ import annotations

from typing import Any, Optional
import numpy as np

from cv_module.base import BaseFaceDetector
from cv_module.factory import create_detector
from cv_module.preprocessors.enhancer import FaceEnhancer
from shared.schemas import FaceDetection


class FacePipeline:
    """Combines a BaseFaceDetector with an optional RGB FaceEnhancer."""

    def __init__(
        self,
        detector: Optional[BaseFaceDetector] = None,
        detector_type: str = "mediapipe",
        min_detection_confidence: float = 0.7,
        padding: float = 0.12,
        use_clahe: bool = False,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: tuple[int, int] = (8, 8),
        **detector_kwargs: Any,
    ) -> None:
        self.detector: BaseFaceDetector = (
            detector
            if detector is not None
            else create_detector(
                detector_type,
                min_detection_confidence=min_detection_confidence,
                padding=padding,
                **detector_kwargs,
            )
        )
        self.enhancer: Optional[FaceEnhancer] = (
            FaceEnhancer(
                clip_limit=clahe_clip_limit,
                tile_grid_size=clahe_tile_grid_size,
                enabled=True,
            )
            if use_clahe
            else None
        )

    def process(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        """Run face detection and optional enhancement on a BGR frame."""
        detections = self.detector.detect(frame_bgr)
        if self.enhancer is not None:
            for det in detections:
                det.crop_rgb = self.enhancer.enhance(det.crop_rgb)
        return detections

    def process_primary(self, frame_bgr: np.ndarray) -> Optional[FaceDetection]:
        """Return the largest detected face by bounding-box area, or None."""
        detections = self.process(frame_bgr)
        if not detections:
            return None
        return max(detections, key=lambda d: d.bbox[2] * d.bbox[3])

    def close(self) -> None:
        """Release underlying detector resources."""
        if self.detector is not None:
            self.detector.close()

    def __enter__(self) -> FacePipeline:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
