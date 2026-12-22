from __future__ import annotations

import cv2
import numpy as np


class FaceEnhancer:
    """Optional RGB face crop contrast enhancer using CLAHE on LAB L-channel."""

    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
        enabled: bool = True,
    ) -> None:
        self.clip_limit = float(clip_limit)
        self.tile_grid_size = tuple(tile_grid_size)
        self.enabled = bool(enabled)
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid_size,
        )

    def enhance(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Apply CLAHE on the L-channel in LAB color space and return an RGB image."""
        if not self.enabled or crop_rgb is None or crop_rgb.size == 0:
            return crop_rgb

        lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_eq = self._clahe.apply(l_chan)
        merged = cv2.merge((l_eq, a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    def __call__(self, crop_rgb: np.ndarray) -> np.ndarray:
        return self.enhance(crop_rgb)
