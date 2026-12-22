from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance and noisy labels in classification tasks.
    FL(p_t) = -alpha * w_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        gamma: float = 2.0,
        reduction: str = "mean",
        weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                f"FocalLoss reduction must be 'mean', 'sum', or 'none', got '{reduction}'."
            )
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

        if weight is not None:
            weight_tensor = torch.as_tensor(weight, dtype=torch.float32).detach().clone()
            if weight_tensor.ndim != 1:
                raise ValueError(
                    "FocalLoss weight must be a 1D tensor of per-class weights, "
                    f"got shape {tuple(weight_tensor.shape)}."
                )
            self.register_buffer("weight", weight_tensor)
        else:
            self.register_buffer("weight", None)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_unweighted = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_unweighted)
        if self.weight is not None:
            weight = self.weight.to(dtype=inputs.dtype)
            ce_loss = F.cross_entropy(
                inputs, targets, weight=weight, reduction="none"
            )
        else:
            ce_loss = ce_unweighted
        focal_loss = self.alpha * ((1.0 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss
