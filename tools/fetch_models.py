#!/usr/bin/env python3
"""Download released model sets (and the scanned-line images used for training) from GitHub Releases.

    python tools/fetch_models.py                 # default model set -> models/v2.8/
    python tools/fetch_models.py --set v2.5 --real-lines
    python tools/fetch_models.py --checkpoints         # Keras weights to fine-tune -> checkpoints/v2.8/

Every file is checked against the SHA-256 below; a mismatch is deleted and reported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "ziii08/aksara-ocr"
RELEASES = {
    # V2.8 trained only Sunda; its Javanese model is the one of V2.5
    "v2.8": {
        "tag": "v2.8.0",
        "info": {"label": "V2.8", "default": True, "order": -1},
        "files": {
            "aksara_jawa_ocr.tflite": "1f3fd23ec651cfb2baa3c63bcc26e04cd3c6a7ded500eb495759b475d1a00466",
            "aksara_sunda_ocr.tflite": "5c9844e7ee5c0040f9806e0834d9efa8465f7af47664c75ae44bceb1b822a348",
            "labels_jawa.json": "22e86d1f11d58ada9ca001e132fbeff34b473b07bf86bde838cec00795501844",
            "labels_sunda.json": "262046a4e7c61727ace2ce7ac6252923e3f76018a7da33f5e82bfecceef52f98",
            "script_filter.json": "ebd5a27b7caef9f273bc931f4b761fcafbd60b0eea9f570e9e91936c5b4c946c",
        },
        # Keras weights of the same models, to warm-start training (INITIAL_WEIGHTS); release name -> local name
        "checkpoints": {
            "aksara_jawa_crnn_v2.5.weights.h5": ("jawa.weights.h5", "43141df1843576e0a56bef4c1c2d51d638d6aefa12d3a2447c2059ab4f53541d"),
            "aksara_sunda_crnn_v2.8.weights.h5": ("sunda.weights.h5", "7486765b23ac4c416e8427a70d94bdd0c8f28bd12472c418e7ad44a11e19e086"),
        },
    },
    "v2.5": {
        "tag": "v2.5.0",
        "info": {"label": "V2.5", "order": 1},
        "files": {
            "aksara_jawa_ocr.tflite": "1f3fd23ec651cfb2baa3c63bcc26e04cd3c6a7ded500eb495759b475d1a00466",
            "aksara_sunda_ocr.tflite": "4c57f3b853991ddb4ec16b4e9bc20c6d2c613d2e179feab279d7d351798089b9",
            "labels_jawa.json": "22e86d1f11d58ada9ca001e132fbeff34b473b07bf86bde838cec00795501844",
            "labels_sunda.json": "262046a4e7c61727ace2ce7ac6252923e3f76018a7da33f5e82bfecceef52f98",
        },
        "checkpoints": {
            "aksara_jawa_crnn_v2.5.weights.h5": ("jawa.weights.h5", "43141df1843576e0a56bef4c1c2d51d638d6aefa12d3a2447c2059ab4f53541d"),
            "aksara_sunda_crnn_v2.5.weights.h5": ("sunda.weights.h5", "608c2685025f9f95d9ae1f17af7a18ed0026f08f4b1e72421ff0935824e29e78"),
        },
    },
}
REAL_LINES = {
    "tag": "data-real-lines-jawa-v2",  # v1 (V2.5 training, 19,030 lines) stays in its own release
    "file": "images.tar",
    "sha256": "90724dd934b899d40c726c5ad14968c7c2474ef758138d5cfe056ae6fc075347",
    "dest": ROOT / "data" / "jawa" / "real_lines" / "images.tar",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(tag: str, name: str, digest: str, dest: Path) -> bool:
    if dest.exists() and sha256(dest) == digest:
        print(f"ok       {dest.relative_to(ROOT)}")
        return True
    url = f"https://github.com/{REPO}/releases/download/{tag}/{name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"download {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "aksara-ocr"}), timeout=60) as r, \
            tmp.open("wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    if sha256(tmp) != digest:
        tmp.unlink()
        print(f"CHECKSUM MISMATCH for {name}: deleted", file=sys.stderr)
        return False
    tmp.replace(dest)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="v2.8", choices=sorted(RELEASES))
    ap.add_argument("--real-lines", action="store_true", help="also the scanned Javanese lines (167 MB, for training)")
    ap.add_argument("--checkpoints", action="store_true", help="also the Keras weights to fine-tune (97 MB) -> checkpoints/<set>/")
    a = ap.parse_args()
    rel, ok = RELEASES[a.set], True
    folder = ROOT / "models" / a.set
    for name, digest in rel["files"].items():
        ok &= fetch(rel["tag"], name, digest, folder / name)
    (folder / "info.json").write_text(json.dumps(rel["info"]) + "\n")
    if a.checkpoints:
        for name, (local, digest) in rel.get("checkpoints", {}).items():
            ok &= fetch(rel["tag"], name, digest, ROOT / "checkpoints" / a.set / local)
    if a.real_lines:
        ok &= fetch(REAL_LINES["tag"], REAL_LINES["file"], REAL_LINES["sha256"], REAL_LINES["dest"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
