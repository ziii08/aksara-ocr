#!/usr/bin/env python3
"""Download released model sets (and the scanned-line images used for training) from GitHub Releases.

    python tools/fetch_models.py                 # default model set -> models/v2.5/
    python tools/fetch_models.py --set v2.5 --real-lines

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
    "v2.5": {
        "tag": "v2.5.0",
        "info": {"label": "V2.5", "default": True, "order": 0},
        "files": {
            "aksara_jawa_ocr.tflite": "1f3fd23ec651cfb2baa3c63bcc26e04cd3c6a7ded500eb495759b475d1a00466",
            "aksara_sunda_ocr.tflite": "4c57f3b853991ddb4ec16b4e9bc20c6d2c613d2e179feab279d7d351798089b9",
            "labels_jawa.json": "22e86d1f11d58ada9ca001e132fbeff34b473b07bf86bde838cec00795501844",
            "labels_sunda.json": "262046a4e7c61727ace2ce7ac6252923e3f76018a7da33f5e82bfecceef52f98",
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
    ap.add_argument("--set", default="v2.5", choices=sorted(RELEASES))
    ap.add_argument("--real-lines", action="store_true", help="also the scanned Javanese lines (167 MB, for training)")
    a = ap.parse_args()
    rel, ok = RELEASES[a.set], True
    folder = ROOT / "models" / a.set
    for name, digest in rel["files"].items():
        ok &= fetch(rel["tag"], name, digest, folder / name)
    (folder / "info.json").write_text(json.dumps(rel["info"]) + "\n")
    if a.real_lines:
        ok &= fetch(REAL_LINES["tag"], REAL_LINES["file"], REAL_LINES["sha256"], REAL_LINES["dest"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
