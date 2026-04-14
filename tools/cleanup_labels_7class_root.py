#!/usr/bin/env python3
"""Remove stray *.png files directly under datasets/labels_7class/ (not in train|val|test).

Old convert_labels wrote masks to OUT_ROOT; correct layout is labels_7class/{train,val,test}/.
Run once after fixing convert_labels:

    python tools/cleanup_labels_7class_root.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "datasets" / "labels_7class"


def main() -> None:
    if not LABELS.is_dir():
        print(f"Not found: {LABELS}")
        return
    removed = 0
    for p in LABELS.iterdir():
        if p.is_file() and p.suffix.lower() == ".png":
            p.unlink()
            removed += 1
    print(f"Removed {removed} orphan PNG(s) from {LABELS}")


if __name__ == "__main__":
    main()
