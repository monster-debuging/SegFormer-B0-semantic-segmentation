#!/usr/bin/env python3
"""
augmentations.py — Reusable albumentations pipelines for BDD100K segmentation.

Usage:
    from augmentations import get_train_transform, get_val_transform
    t = get_train_transform(img_size=(720, 1280))
"""

from typing import Sequence

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transform(
    img_size: Sequence[int, int] = (720, 1280),
    *,
    p: float = 0.9,
) -> A.Compose:
    """
    Training augmentation pipeline:
      - RandomResizedCrop (multi-scale)
      - HorizontalFlip
      - ColorJitter
      - GaussNoise
      - GaussianBlur
      - RandomFog
    """
    h, w = img_size
    return A.Compose([
        A.RandomResizedCrop(size=(h, w), scale=(0.5, 1.0), ratio=(0.9, 1.1), p=p),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05,
            p=0.5,
        ),
        A.GaussNoise(std_range=(0.02, 0.08), mean_range=(0.0, 0.0), p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.RandomFog(
            fog_coef_range=(0.05, 0.3),
            alpha_coef=0.08,
            p=0.2,
        ),
    ])


def get_val_transform(img_size: Sequence[int, int] = (720, 1280)) -> A.Compose:
    """Validation / inference pipeline: resize to fixed size."""
    h, w = img_size
    return A.Compose([
        A.Resize(height=h, width=w),
    ])
