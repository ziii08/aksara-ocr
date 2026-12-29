#!/usr/bin/env python3
"""Fingerprint of everything that decides a generated dataset, so run_all.sh never trains on
images made by older code or other settings (an old dataset was once reused silently for months).

    python training/dataset_config.py <script> <train_samples> <val_samples> <natural_ratio> <seed>
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KNOBS = ("LIGHT_BG_RATIO", "CONTINUOUS_RATIO", "INFERENCE_LIKE_RATIO", "GLYPH_VARIATION_RATIO", "CLUTTER_RATIO",
         "SPELLING_VARIATION_RATIO", "REALISTIC_RATIO", "WIKISOURCE_RATIO", "OLD_PRINT_RATIO", "REAL_REPEAT", "REAL_BOOK_CAP",
         "MINIMAL_PAIR_RATIO", "RESTYLE_RATIO", "SMALL_RATIO", "BLUR_RATIO",
         "IMG_WIDTH")


def fingerprint(script: str, args: list[str]) -> str:
    h = hashlib.sha256()
    h.update(repr((script, args, [(k, os.environ.get(k, "")) for k in KNOBS])).encode())
    files = [ROOT / "training" / "generate_sequence.py", ROOT / "training" / "realistic.py",
             ROOT / "aksara_ocr" / "vocab.py", ROOT / "aksara_ocr" / "orthography.py",
             ROOT / "aksara_ocr" / "scan_labels.py"]
    files += sorted((ROOT / "data" / script).rglob("*.json*"))
    files += sorted((ROOT / "data" / "fonts" / script).glob("*.[ot]tf"))
    for path in files:
        h.update(path.relative_to(ROOT).as_posix().encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    tar = ROOT / "data" / script / "real_lines" / "images.tar"
    if tar.exists():
        h.update(f"images.tar {tar.stat().st_size}".encode())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    print(fingerprint(sys.argv[1], sys.argv[2:]))
