"""Centralized runtime configuration for Smart QA System."""

from typing import Optional

# Computer Vision configuration
DETECTOR_TYPE: str = "mediapipe"
DETECTION_CONFIDENCE: float = 0.7
BBOX_PADDING: float = 0.05
USE_CLAHE: bool = False
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID_SIZE: tuple[int, int] = (8, 8)

# Deep Learning configuration
MODEL_ARCH: str = "hsemotion_b0"
CHECKPOINT_PATH: str = "dl_module/checkpoints/emotion_model.pth"
TEMPERATURE: float = 1.0
USE_TTA: bool = True
EMA_ALPHA: float = 0.3
DEVICE: Optional[str] = None

# Camera / Capture configuration
CAMERA_INDEX: int = 0
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480

# Classification labels & HUD display colors (BGR)
CLASS_NAMES: list[str] = ["Negative", "Neutral", "Positive"]
EMOTION_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Positive": (0, 255, 0),
    "Neutral": (255, 255, 0),
    "Negative": (0, 0, 255),
}
