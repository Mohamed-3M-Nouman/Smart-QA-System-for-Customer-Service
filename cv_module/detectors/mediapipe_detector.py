from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from cv_module.base import BaseFaceDetector
from shared.schemas import FaceDetection


class MediaPipeFaceDetector(BaseFaceDetector):
    """Real-time face detector powered by MediaPipe 0.10.5 FaceDetection."""

    def __init__(
        self,
        min_detection_confidence: float = 0.7,
        model_selection: int = 0,
        padding: float = 0.12,
    ) -> None:
        """
        Initialize the MediaPipe face detector.

        Args:
            min_detection_confidence: Minimum detection confidence in [0.0, 1.0].
            model_selection: 0 for short-range (<= 2m), 1 for full-range (<= 5m).
            padding: Fractional padding added around each bounding box prior to cropping.
        """
        if padding < 0.0:
            raise ValueError(f"padding must be non-negative, got {padding}")

        self.min_detection_confidence = float(min_detection_confidence)
        self.model_selection = int(model_selection)
        self.padding = float(padding)

        self.mp_face_detection = mp.solutions.face_detection
        self.detector = self.mp_face_detection.FaceDetection(
            model_selection=self.model_selection,
            min_detection_confidence=self.min_detection_confidence,
        )

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        """Detect faces in a BGR frame and return padded, bounds-clamped RGB crops."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        ih, iw = frame_bgr.shape[:2]
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb_frame)

        detections: list[FaceDetection] = []
        if not results.detections:
            return detections

        for detection in results.detections:
            bbox_rel = detection.location_data.relative_bounding_box
            x = int(bbox_rel.xmin * iw)
            y = int(bbox_rel.ymin * ih)
            w = int(bbox_rel.width * iw)
            h = int(bbox_rel.height * ih)

            if w <= 0 or h <= 0:
                continue

            pad_x = int(round(w * self.padding))
            pad_y = int(round(h * self.padding))

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(iw, x + w + pad_x)
            y2 = min(ih, y + h + pad_y)

            clamped_w = x2 - x1
            clamped_h = y2 - y1
            if clamped_w <= 0 or clamped_h <= 0:
                continue

            crop_rgb = rgb_frame[y1:y2, x1:x2].copy()
            if crop_rgb.size == 0:
                continue

            confidence = float(detection.score[0]) if detection.score else 0.0
            detections.append(
                FaceDetection(
                    bbox=(x1, y1, clamped_w, clamped_h),
                    crop_rgb=crop_rgb,
                    confidence=confidence,
                )
            )

        return detections

    def close(self) -> None:
        """Release MediaPipe detector resources."""
        if hasattr(self, "detector") and self.detector is not None:
            self.detector.close()
            self.detector = None
