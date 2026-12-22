from __future__ import annotations

from typing import Any
import torch.nn as nn

from dl_module.models.convnext import ConvNeXtEmotionModel
from dl_module.models.custom_cnn import CustomEmotionCNN
from dl_module.models.efficientnet import EfficientNetEmotionModel
from dl_module.models.face_backbone import HSEmotionModel


def create_model(
    arch: str,
    num_classes: int = 3,
    pretrained: bool = False,
    **kwargs: Any,
) -> nn.Module:
    """
    Build an emotion classification model by architecture name.

    Supported architectures:
        - "custom_cnn"
        - "efficientnet_b0"
        - "convnext_tiny"
        - "hsemotion_b0"
        - "hsemotion_b2"
    """
    normalized = arch.strip().lower()
    if normalized == "custom_cnn":
        return CustomEmotionCNN(num_classes=num_classes)

    if normalized == "efficientnet_b0":
        return EfficientNetEmotionModel(
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs,
        )

    if normalized == "convnext_tiny":
        return ConvNeXtEmotionModel(
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs,
        )

    if normalized == "hsemotion_b0":
        return HSEmotionModel(
            variant="b0",
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs,
        )

    if normalized == "hsemotion_b2":
        return HSEmotionModel(
            variant="b2",
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs,
        )

    raise ValueError(
        f"Unsupported model architecture '{arch}'. "
        "Expected 'custom_cnn', 'efficientnet_b0', 'convnext_tiny', "
        "'hsemotion_b0', or 'hsemotion_b2'."
    )
