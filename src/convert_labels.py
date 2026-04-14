#!/usr/bin/env python3
"""
convert_labels.py — Convert BDD100K 19-class segmentation masks to 7-class.

Reads split_manifest.json, maps each PNG through BDD_19_TO_7, writes to labels_7class/.
Supports multiprocessing and verification against original masks.
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).parent.parent.resolve()
MANIFEST_PATH = ROOT / "datasets" / "split_manifest.json"
OUT_ROOT = ROOT / "datasets" / "labels_7class"

# BDD100K 19-class → 7-class (0-6), ignore → 255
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
# Everything not in the dict (255, etc.) → 255 (ignore)
IGNORE_VAL = 255


def _remap_mask(args: tuple[str, Path, str]) -> tuple:
    """Load a mask, remap 19-class → 7-class, save under out_dir / split /."""
    mask_path, out_root, split = args
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        return mask_path, False, "failed to read"

    mapped = np.full_like(mask, IGNORE_VAL)
    for src, dst in BDD_19_TO_7.items():
        mapped[mask == src] = dst

    stem = Path(mask_path).stem
    if stem.endswith("_train_id"):
        stem = stem[:-9]
    split_dir = out_root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    out_path = split_dir / f"{stem}.png"
    cv2.imwrite(str(out_path), mapped)
    return mask_path, True, str(out_path)


def verify_remap(original_path: str, converted_path: str) -> dict:
    """Spot-check one mask pair: class distribution."""
    orig = cv2.imread(original_path, cv2.IMREAD_UNCHANGED)
    conv = cv2.imread(converted_path, cv2.IMREAD_UNCHANGED)
    if orig is None or conv is None:
        return {"ok": False, "reason": "read error"}

    # Check that mapped classes are in range [0, 6] and 255
    valid = conv[np.where(conv != IGNORE_VAL)]
    if valid.size > 0 and (valid.max() > 6 or valid.min() < 0):
        return {"ok": False, "reason": f"values out of range: {valid.min()}-{valid.max()}"}

    # Check that non-ignored pixels preserved after masking
    orig_nz = np.count_nonzero(orig != IGNORE_VAL)
    conv_nz = np.count_nonzero(conv != IGNORE_VAL)
    if orig_nz > 0 and conv_nz == 0:
        return {"ok": False, "reason": "all non-ignore pixels vanished"}

    return {"ok": True, "orig_nonzero": int(orig_nz), "conv_nonzero": int(conv_nz)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert BDD100K 19-class → 7-class masks")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH,
                        help="Path to split_manifest.json")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of parallel workers")
    parser.add_argument("--verify", action="store_true",
                        help="Run verification on converted masks")
    args = parser.parse_args()

    if not args.manifest.exists():
        print(f"[ERROR] Manifest not found: {args.manifest}")
        sys.exit(1)

    with open(args.manifest) as f:
        manifest = json.load(f)

    # (mask_path, split) so outputs go to labels_7class/{train|val|test}/
    jobs: list[tuple[str, Path, str]] = []
    for split in ("train", "val", "test"):
        for _img_path, mask_path in manifest.get(split, []):
            jobs.append((mask_path, OUT_ROOT, split))

    print(f"Converting {len(jobs)} masks → {OUT_ROOT}/{{train,val,test}}/ ...")

    for split in ("train", "val", "test"):
        (OUT_ROOT / split).mkdir(parents=True, exist_ok=True)

    with mp.Pool(args.workers) as pool:
        results = pool.map(_remap_mask, jobs)

    ok_count = sum(1 for _, ok, _ in results if ok)
    print(f"\nConverted: {ok_count}/{len(jobs)} successful")

    if args.verify:
        print("\nVerifying converted masks ...")
        verify_results = []
        for (mask_path, _out_root, _split), (_, ok, conv_path) in zip(jobs, results):
            if not ok:
                continue
            result = verify_remap(mask_path, str(conv_path))
            result["path"] = mask_path
            verify_results.append(result)

        failed = [r for r in verify_results if not r["ok"]]
        print(f"Verification: {len(verify_results) - len(failed)}/{len(verify_results)} OK")
        for r in failed[:5]:
            print(f"  FAIL: {r['path']} — {r['reason']}")

    print("\nDone.")


if __name__ == "__main__":
    main()
