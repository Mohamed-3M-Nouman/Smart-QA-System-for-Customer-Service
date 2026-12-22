from __future__ import annotations

from typing import Any

from cv_module.base import BaseFaceDetector


def create_detector(name: str, **kwargs: Any) -> BaseFaceDetector:
    """
    Instantiate a face detector by registry name.

    Supported names:
        - "mediapipe" (alias: "mp")
        - "yolo" (alias: "yolov8")
    """
    normalized = name.strip().lower()
    if normalized in ("mediapipe", "mp"):
        from cv_module.detectors.mediapipe_detector import MediaPipeFaceDetector

        return MediaPipeFaceDetector(**kwargs)

    if normalized in ("yolo", "yolov8"):
        from cv_module.detectors.yolo_detector import YoloFaceDetector

        return YoloFaceDetector(**kwargs)

    raise ValueError(
        f"Unsupported detector '{name}'. Expected one of: 'mediapipe', 'yolo'."
    )
