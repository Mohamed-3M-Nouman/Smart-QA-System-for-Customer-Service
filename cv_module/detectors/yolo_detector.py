from __future__ import annotations

import cv2
import numpy as np

from cv_module.base import BaseFaceDetector
from shared.schemas import FaceDetection


class YoloFaceDetector(BaseFaceDetector):
    """Optional YOLOv8 face detector wrapping Ultralytics + Hugging Face Hub."""

    def __init__(
        self,
        repo_id: str = "arnabdhar/YOLOv8-Face-Detection",
        filename: str = "model.pt",
        min_detection_confidence: float = 0.5,
        padding: float = 0.12,
    ) -> None:
        """
        Initialize the YOLOv8 face detector.

        Optional dependencies (`huggingface_hub`, `ultralytics`) are imported lazily
        so importing `cv_module` does not require them or pull in PyTorch.
        """
        if padding < 0.0:
            raise ValueError(f"padding must be non-negative, got {padding}")

        try:
            from huggingface_hub import hf_hub_download
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "YoloFaceDetector requires 'ultralytics' and 'huggingface_hub'. "
                "Install them with: pip install ultralytics huggingface_hub"
            ) from exc

        self.min_detection_confidence = float(min_detection_confidence)
        self.padding = float(padding)

        model_path = hf_hub_download(repo_id=repo_id, filename=filename)
        self.model = YOLO(model_path)

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        """Detect faces in a BGR frame using YOLOv8 and return padded RGB crops."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        ih, iw = frame_bgr.shape[:2]
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.model(frame_bgr, conf=self.min_detection_confidence, verbose=False)

        detections: list[FaceDetection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        for box in boxes:
            x1_raw, y1_raw, x2_raw, y2_raw = box.xyxy[0].tolist()
            w = max(0.0, x2_raw - x1_raw)
            h = max(0.0, y2_raw - y1_raw)
            if w <= 0 or h <= 0:
                continue

            pad_x = int(round(w * self.padding))
            pad_y = int(round(h * self.padding))

            x1 = max(0, int(x1_raw) - pad_x)
            y1 = max(0, int(y1_raw) - pad_y)
            x2 = min(iw, int(x2_raw) + pad_x)
            y2 = min(ih, int(y2_raw) + pad_y)

            clamped_w = x2 - x1
            clamped_h = y2 - y1
            if clamped_w <= 0 or clamped_h <= 0:
                continue

            crop_rgb = rgb_frame[y1:y2, x1:x2].copy()
            if crop_rgb.size == 0:
                continue

            conf = float(box.conf[0].item()) if box.conf is not None and len(box.conf) > 0 else 0.0
            detections.append(
                FaceDetection(
                    bbox=(x1, y1, clamped_w, clamped_h),
                    crop_rgb=crop_rgb,
                    confidence=conf,
                )
            )

        return detections
