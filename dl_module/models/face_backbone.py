from __future__ import annotations

from collections.abc import Mapping
import os
from typing import Optional

import timm
import torch
import torch.nn as nn


class HSEmotionModel(nn.Module):
    """
    timm EfficientNet backbone wrapper compatible with HSEmotion weights
    (VGGFace2 + AffectNet) and 2-stage fine-tuning.
    """

    VARIANT_MAP: dict[str, str] = {
        "b0": "tf_efficientnet_b0.ns_jft_in1k",
        "b2": "tf_efficientnet_b2.ns_jft_in1k",
    }
    HEAD_KEY_PREFIXES: tuple[str, ...] = ("classifier.", "fc.", "head.")

    def __init__(
        self,
        variant: str = "b0",
        num_classes: int = 3,
        pretrained: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        variant_key = variant.strip().lower()
        if variant_key not in self.VARIANT_MAP:
            raise ValueError(
                f"Unsupported HSEmotion variant '{variant}'. Expected 'b0' or 'b2'."
            )

        self.variant = variant_key
        self.timm_name = self.VARIANT_MAP[variant_key]
        self.backbone = timm.create_model(
            self.timm_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters while keeping the classifier head trainable."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self, last_n_blocks: Optional[int] = -1) -> None:
        """
        Unfreeze either the entire backbone (when `last_n_blocks` is None or <= 0)
        or the final `last_n_blocks` blocks plus conv_head, bn2, and classifier.
        """
        if last_n_blocks is None or last_n_blocks <= 0:
            for param in self.backbone.parameters():
                param.requires_grad = True
            return

        self.freeze_backbone()
        total_blocks = len(self.backbone.blocks)
        blocks_to_unfreeze = min(last_n_blocks, total_blocks)
        for block in self.backbone.blocks[total_blocks - blocks_to_unfreeze :]:
            for param in block.parameters():
                param.requires_grad = True
        for module in (self.backbone.conv_head, self.backbone.bn2, self.backbone.classifier):
            for param in module.parameters():
                param.requires_grad = True

    def load_face_pretrained_weights(self, weight_path: str) -> tuple[int, int]:
        """
        Training-only helper to load backbone weights from an external HSEmotion .pt
        checkpoint (pickled nn.Module, checkpoint dict, or raw state_dict).
        """
        if not os.path.isfile(weight_path):
            raise FileNotFoundError(
                f"Face-pretrained checkpoint not found: {weight_path}"
            )

        obj = torch.load(weight_path, map_location="cpu", weights_only=False)
        if isinstance(obj, nn.Module):
            raw_state: Mapping[str, object] = obj.state_dict()
        elif isinstance(obj, Mapping):
            if "model_state_dict" in obj and isinstance(obj["model_state_dict"], Mapping):
                raw_state = obj["model_state_dict"]
            elif "state_dict" in obj and isinstance(obj["state_dict"], Mapping):
                raw_state = obj["state_dict"]
            else:
                raw_state = obj
        else:
            raise TypeError(f"Unsupported checkpoint object type: {type(obj)}")

        target_state = self.backbone.state_dict()
        backbone_keys = [
            key for key in target_state if not key.startswith(self.HEAD_KEY_PREFIXES)
        ]
        total_backbone_keys = len(backbone_keys)

        filtered: dict[str, torch.Tensor] = {}
        for raw_key, value in raw_state.items():
            key = str(raw_key)
            while key.startswith(("backbone.", "module.")):
                if key.startswith("backbone."):
                    key = key[len("backbone.") :]
                else:
                    key = key[len("module.") :]

            if key.startswith(self.HEAD_KEY_PREFIXES):
                continue
            if key not in target_state or not isinstance(value, torch.Tensor):
                continue
            if tuple(value.shape) != tuple(target_state[key].shape):
                continue
            filtered[key] = value

        matched_count = len(filtered)
        if total_backbone_keys == 0 or (matched_count / total_backbone_keys) < 0.90:
            missing = [key for key in backbone_keys if key not in filtered]
            pct = (matched_count / max(1, total_backbone_keys)) * 100.0
            raise RuntimeError(
                f"Face-pretrained weight mismatch for '{weight_path}': matched "
                f"{matched_count}/{total_backbone_keys} ({pct:.1f}%) backbone keys "
                f"(required >= 90%). Sample missing keys: {missing[:10]}"
            )

        self.backbone.load_state_dict(filtered, strict=False)
        return matched_count, total_backbone_keys
