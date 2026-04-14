#!/usr/bin/env python3
"""
split_dataset.py — Split BDD100K 10k images into train/val/test.

Expected layout (after unzip of bdd110k_10k.zip):
  bdd110k_10k/
    train/    ← 7000 × *.jpg
    val/      ← 1000 × *.jpg
    test/     ← 2000 × *.jpg (no mask, inference only)

  labels/
    train/    ← 7000 × *_train_id.png
    val/      ← 1000 × *_train_id.png

This script:
  1. Reads all (image, mask) pairs
  2. Shuffles with a fixed seed
  3. Splits 85/10/5 and writes manifest JSON
  4. Optionally creates flat symlink structure
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).parent.parent.resolve()
# Default to bdd110k_10k (flat structure: train/val/test at root)
DEFAULT_ROOT = ROOT / "datasets" / "bdd110k_10k"
SPLIT_OUT = ROOT / "datasets" / "split_manifest.json"

# BDD100K full 19-class → 7-class mapping (road/sidewalk/building/wall/fence/vegetation/background)
BDD_19_TO_7 = {
    0: 0,   # road
    1: 1,   # sidewalk
    2: 2,   # building
    3: 3,   # wall
    4: 4,   # fence
    5: 5,   # vegetation
    6: 6,   7: 6,   8: 6,   9: 6,   10: 6,
    11: 6,  12: 6,  13: 6,  14: 6,  15: 6,  16: 6,  17: 6,  18: 6,
}


def find_pairs(root: Path) -> List[Tuple[Path, Path]]:
    """Walk root to find (image_path, mask_path) pairs."""
    pairs = []
    for split in ("train", "val"):
        img_dir = root / split
        mask_dir = root.parent / "labels" / split
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            stem = img_path.stem
            # Mask names have _train_id suffix
            mask_path = mask_dir / f"{stem}_train_id.png"
            if mask_path.exists():
                pairs.append((str(img_path), str(mask_path)))
            else:
                print(f"  [WARN] No mask for {img_path.name}, skipping.")
    return pairs


def split_pairs(
    pairs: List[Tuple[str, str]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict:
    """Split pairs into train/val/test with deterministic shuffle."""
    random.seed(seed)
    indices = list(range(len(pairs)))
    random.shuffle(indices)

    n = len(pairs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    return {
        "train": [pairs[i] for i in indices[:n_train]],
        "val":   [pairs[i] for i in indices[n_train:n_train + n_val]],
        "test":  [pairs[i] for i in indices[n_train + n_val:]],
    }


def write_flat_symlinks(manifest: dict, root: Path) -> None:
    """Create flat directory with symlinks: images/{split}/xxx.jpg, masks/{split}/xxx.png."""
    flat_root = root.parent / "flat"
    for split in ("train", "val", "test"):
        (flat_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (flat_root / "masks" / split).mkdir(parents=True, exist_ok=True)
        for img_path, mask_path in manifest[split]:
            img_name = Path(img_path).name
            mask_name = Path(mask_path).name
            (flat_root / "images" / split / img_name).symlink_to(img_path)
            (flat_root / "masks" / split / mask_name).symlink_to(mask_path)
    print(f"\nFlat symlinks created under: {flat_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split BDD100K into train/val/test")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="Root of extracted BDD100K 10k dataset")
    parser.add_argument("--out", type=Path, default=SPLIT_OUT,
                        help="Output manifest JSON path")
    parser.add_argument("--train-ratio", type=float, default=0.85)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--flat", action="store_true",
                        help="Also create flat symlink structure")
    args = parser.parse_args()

    print("=" * 60)
    print("  BDD100K Dataset Splitter")
    print("=" * 60)

    if not args.root.exists():
        print(f"[ERROR] Dataset root not found: {args.root}")
        sys.exit(1)

    print(f"\nScanning: {args.root}")
    pairs = find_pairs(args.root)
    print(f"Found {len(pairs)} valid (image, mask) pairs")

    if len(pairs) == 0:
        print("[ERROR] No valid pairs found. Expected:")
        print("  bdd110k_10k/train/*.jpg + labels/train/*_train_id.png")
        print("  bdd110k_10k/val/*.jpg   + labels/val/*_train_id.png")
        sys.exit(1)

    manifest = split_pairs(pairs, args.train_ratio, args.val_ratio, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest written to: {args.out}")
    for split, ps in manifest.items():
        print(f"  {split:5s}: {len(ps)} samples")

    if args.flat:
        write_flat_symlinks(manifest, args.root)

    print("\n" + "=" * 60)
    print("  Split complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
