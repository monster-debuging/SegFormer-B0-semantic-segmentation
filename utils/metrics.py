#!/usr/bin/env python3
"""
metrics.py — Segmentation metrics: mIoU and pixel accuracy.
"""

import torch
import torch.nn.functional as F


def compute_miou(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> dict:
    """
    Compute per-class IoU and mean IoU.

    Args:
        preds:   Predicted class indices, shape [B, H, W] or [B, C, H, W].
                 If 4D with C > 1, argmax is applied.
        targets: Ground truth class indices, shape [B, H, W].
        num_classes: Total number of classes.
        ignore_index: Class to ignore (default 255).

    Returns:
        dict with keys: miou (float), per_class_iou (list), pixel_accuracy (float).
    """
    # Argmax if logits provided
    if preds.dim() == 4:
        preds = preds.argmax(dim=1)

    preds = preds.flatten()
    targets = targets.flatten()

    # Mask valid pixels
    valid = targets != ignore_index
    preds_valid = preds[valid]
    targets_valid = targets[valid]

    # Per-class IoU
    ious = []
    per_class_iou = []
    for cls in range(num_classes):
        pred_cls = preds_valid == cls
        target_cls = targets_valid == cls
        intersection = (pred_cls & target_cls).float().sum().item()
        union = (pred_cls | target_cls).float().sum().item()
        if union > 0:
            iou = intersection / union
        else:
            iou = float("nan")
        per_class_iou.append(iou)
        ious.append(iou)

    # Mean IoU (excluding NaN)
    valid_ious = [x for x in ious if not (x != x)]  # filter NaN
    miou = sum(valid_ious) / len(valid_ious) if valid_ious else 0.0

    # Pixel accuracy
    pixel_accuracy = (preds_valid == targets_valid).float().mean().item()

    return {
        "miou": miou,
        "per_class_iou": per_class_iou,
        "pixel_accuracy": pixel_accuracy,
    }
