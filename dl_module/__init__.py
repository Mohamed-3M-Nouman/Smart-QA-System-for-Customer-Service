"""Deep Learning module for Facial Emotion Inference and Training."""

from dl_module.classifier import EmotionClassifier
from dl_module.models.factory import create_model

__all__ = ["EmotionClassifier", "create_model"]
