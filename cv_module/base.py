from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

from shared.schemas import FaceDetection


class BaseFaceDetector(ABC):
    """Abstract interface for all face detection backends."""

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        """Detect faces in a BGR frame and return RGB face crops with bounding boxes."""

    def close(self) -> None:
        """Release detector resources if applicable."""

    def __enter__(self) -> BaseFaceDetector:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
