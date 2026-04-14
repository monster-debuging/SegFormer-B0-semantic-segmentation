#!/usr/bin/env python3
"""
losses.py — Segmentation losses for BDD100K 7-class task.

DiceFocalLoss combines:
  - Focal loss (handles class imbalance, down-weights easy examples)
  - Dice loss  (directly optimizes IoU overlap)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceFocalLoss(nn.Module):
    """
    Combined Dice + Focal loss for multi-class segmentation.

    Args:
        num_classes: Number of output classes (including background).
        alpha:       Focal loss weight coefficient (default 0.25).
        gamma:       Focal loss focusing parameter (default 2.0).
        smooth:      Dice smoothing to avoid division by zero.
        reduction:   "mean" | "none".
    """

    def __init__(
        self,
        num_classes: int = 7,
        alpha: float = 0.25,
        gamma: float = 2.0,
        smooth: float = 1e-6,
        reduction: str = "mean",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth
        self.reduction = reduction

    def focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Binary focal loss applied per-channel (one-vs-rest for each class).

        Args:
            logits:  Shape [B, C, H, W] — raw model output (before softmax).
            targets: Shape [B, H, W] — class indices [0, num_classes).
        """
        ce = F.cross_entropy(
            logits, targets, reduction="none", ignore_index=255
        )
        pt = torch.exp(-ce)
        focal_weight = (1 - pt) ** self.gamma
        if self.alpha is not None:
            focal_weight = self.alpha * focal_weight
        return focal_weight * ce

    def dice_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Soft Dice loss applied per-channel.

        Args:
            logits:  Shape [B, C, H, W].
            targets: Shape [B, H, W] (class indices).
        """
        num_classes = logits.size(1)
        prob = F.softmax(logits, dim=1)

        # One-hot encode targets: [B, C, H, W]
        target_one_hot = F.one_hot(
            targets.clamp(min=0, max=num_classes - 1),
            num_classes=num_classes,
        ).permute(0, 3, 1, 2).float()

        # Mask out ignore region
        mask = (targets != 255).float().unsqueeze(1)
        prob = prob * mask
        target_one_hot = target_one_hot * mask

        intersection = (prob * target_one_hot).sum(dim=(2, 3))
        cardinality = prob.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean(dim=1)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Combined Dice + Focal loss.

        Args:
            logits:  Model output, shape [B, C, H, W].
            targets: Ground truth class indices, shape [B, H, W].
        """
        focal = self.focal_loss(logits, targets)
        dice = self.dice_loss(logits, targets)

        if self.reduction == "mean":
            return focal.mean() + dice.mean()
        elif self.reduction == "sum":
            return focal.sum() + dice.sum()
        return focal + dice
