"""Face detector implementations."""

from cv_module.detectors.mediapipe_detector import MediaPipeFaceDetector
from cv_module.detectors.yolo_detector import YoloFaceDetector

__all__ = ["MediaPipeFaceDetector", "YoloFaceDetector"]
