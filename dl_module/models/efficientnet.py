from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torchvision import models


class EfficientNetEmotionModel(nn.Module):
    """
    EfficientNet-B0 backbone adapted for 3-class facial emotion classification
    with 2-stage fine-tuning helpers.
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features=in_features, out_features=num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def freeze_backbone(self) -> None:
        """Freeze all feature-extractor blocks while keeping the classifier head trainable."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self, last_n_blocks: Optional[int] = -1) -> None:
        """
        Freeze the feature extractor, then unfreeze either the entire backbone
        (when `last_n_blocks` is None or <= 0) or the final `last_n_blocks`
        blocks of `self.backbone.features` alongside the classifier head.
        """
        self.freeze_backbone()

        if last_n_blocks is None or last_n_blocks <= 0:
            for param in self.backbone.features.parameters():
                param.requires_grad = True
            return

        total_blocks = len(self.backbone.features)
        blocks_to_unfreeze = min(last_n_blocks, total_blocks)
        for block in self.backbone.features[total_blocks - blocks_to_unfreeze :]:
            for param in block.parameters():
                param.requires_grad = True
