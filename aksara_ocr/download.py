"""Download released model sets (and the scanned-line images used for training) from GitHub Releases.

    aksara-ocr --download                        # installed package: default model set -> user cache
    python tools/fetch_models.py                 # repository checkout: -> models/

Every file is checked against the SHA-256 below; a mismatch is deleted and reported.
An interrupted download is retried and goes on where it stopped, also in a later run.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .models import data_home, model_sets

REPO = "ziii08/aksara-ocr"
DEFAULT = "v3.1"
ATTEMPTS, PAUSE = 5, 2  # tries per file, seconds before the next one (times the try number)
RELEASES = {
    # adds Balinese; the Javanese and Sundanese models are those of V3.0
    "v3.1": {
        "tag": "v3.1.0",
        "info": {"label": "V3.1", "default": True, "order": -3},
        "files": {
            "aksara_bali_ocr.tflite": "7552409106812edf53be1d0c1f6c9d9e59f32727e6d42cee29e7f6185e592950",
            "aksara_jawa_ocr.tflite": "8a71bfe9b0c2211ec2de34ca4152eaff7b1b4064c7fe6fb38435203f93103ceb",
            "aksara_sunda_ocr.tflite": "9935fcb6913151646ef3203ba980436371ef04956a571c4308a7eed4e363fb85",
            "labels_bali.json": "3788add8ef7f640f78fb435ca408a48b33a5962b6aed163685dcbeb0f8345077",
            "labels_jawa.json": "22e86d1f11d58ada9ca001e132fbeff34b473b07bf86bde838cec00795501844",
            "labels_sunda.json": "262046a4e7c61727ace2ce7ac6252923e3f76018a7da33f5e82bfecceef52f98",
            "script_filter.json": "534797d88b079eff1551b2224c94263f552e9968e4b774e8a54f3835fce8657a",
        },
        # Keras weights of the same models, to warm-start training (INITIAL_WEIGHTS); release name -> local name
        "checkpoints": {
            "aksara_bali_crnn_v3.1.weights.h5": ("bali.weights.h5", "ecafbc29dac3a929b976d853497c1f7c8d3c20af008c2d2b1a1b340bff43a09b"),
            "aksara_jawa_crnn_v3.0.weights.h5": ("jawa.weights.h5", "cfee30398dc704c183ec89d812984f3e8dad1060029b0a4dbec505ee7af07c0d"),
            "aksara_sunda_crnn_v3.0.weights.h5": ("sunda.weights.h5", "fb3fe7c29c1c38c59af0a6fde1422e967fd87827748198d1a827ad952ef9a4a7"),
        },
    },
    "v3.0": {
        "tag": "v3.0.0",
        "info": {"label": "V3.0", "order": -2},
        "files": {
            "aksara_jawa_ocr.tflite": "8a71bfe9b0c2211ec2de34ca4152eaff7b1b4064c7fe6fb38435203f93103ceb",
            "aksara_sunda_ocr.tflite": "9935fcb6913151646ef3203ba980436371ef04956a571c4308a7eed4e363fb85",
            "labels_jawa.json": "22e86d1f11d58ada9ca001e132fbeff34b473b07bf86bde838cec00795501844",
            "labels_sunda.json": "262046a4e7c61727ace2ce7ac6252923e3f76018a7da33f5e82bfecceef52f98",
            "script_filter.json": "ebd5a27b7caef9f273bc931f4b761fcafbd60b0eea9f570e9e91936c5b4c946c",
        },
        # Keras weights of the same models, to warm-start training (INITIAL_WEIGHTS); release name -> local name
        "checkpoints": {
            "aksara_jawa_crnn_v3.0.weights.h5": ("jawa.weights.h5", "cfee30398dc704c183ec89d812984f3e8dad1060029b0a4dbec505ee7af07c0d"),
            "aksara_sunda_crnn_v3.0.weights.h5": ("sunda.weights.h5", "fb3fe7c29c1c38c59af0a6fde1422e967fd87827748198d1a827ad952ef9a4a7"),
        },
    },
    # V2.8 and V2.9 trained only Sunda; their Javanese model is the one of V2.5
    "v2.9": {
        "tag": "v2.9.0",
        "info": {"label": "V2.9", "order": -1},
        "files": {
            "aksara_jawa_ocr.tflite": "1f3fd23ec651cfb2baa3c63bcc26e04cd3c6a7ded500eb495759b475d1a00466",
            "aksara_sunda_ocr.tflite": "969e3a72b355193e57b636e2cf1a464cf117f4bffffb115ea4fbe54aa26807f7",
            "labels_jawa.json": "22e86d1f11d58ada9ca001e132fbeff34b473b07bf86bde838cec00795501844",
            "labels_sunda.json": "262046a4e7c61727ace2ce7ac6252923e3f76018a7da33f5e82bfecceef52f98",
            "script_filter.json": "ebd5a27b7caef9f273bc931f4b761fcafbd60b0eea9f570e9e91936c5b4c946c",
        },
        # Keras weights of the same models, to warm-start training (INITIAL_WEIGHTS); release name -> local name
        "checkpoints": {
            "aksara_jawa_crnn_v2.5.weights.h5": ("jawa.weights.h5", "43141df1843576e0a56bef4c1c2d51d638d6aefa12d3a2447c2059ab4f53541d"),
            "aksara_sunda_crnn_v2.9.weights.h5": ("sunda.weights.h5", "09da56a4a7f10bb47b268547080822464039891f16acbc2675913bdb35aeedaf"),
        },
    },
    "v2.8": {
        "tag": "v2.8.0",
        "info": {"label": "V2.8", "order": 0},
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
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, part: Path) -> None:
    """Download to `part`, continuing after the bytes it already has when the server allows it."""
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "aksara-ocr"}
    if have:
        headers["Range"] = f"bytes={have}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        left = r.headers.get("Content-Length")
        with part.open("ab" if have and r.status == 206 else "wb") as f:
            got = 0
            while block := r.read(1 << 16):
                f.write(block)
                got += len(block)
    if left is not None and got < int(left):  # a closed connection ends read() without an error
        raise ConnectionError(f"{got} of {left} bytes")


def fetch(tag: str, name: str, digest: str, dest: Path) -> bool:
    if dest.exists() and sha256(dest) == digest:
        print(f"ok       {dest}", file=sys.stderr)
        return True
    url = f"https://github.com/{REPO}/releases/download/{tag}/{name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"download {url}", file=sys.stderr)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            download(url, tmp)
            break
        except urllib.error.HTTPError as e:
            if e.code == 416:  # the .part file is already complete (or too long: the checksum tells)
                break
            if e.code < 500 or attempt == ATTEMPTS:
                raise
            reason = e
        except (OSError, http.client.HTTPException) as e:  # dropped connection, timeout, broken TLS record
            if attempt == ATTEMPTS:
                raise
            reason = e
        print(f"interrupted ({reason}); retry {attempt} of {ATTEMPTS - 1}", file=sys.stderr)
        time.sleep(PAUSE * attempt)
    if sha256(tmp) != digest:
        tmp.unlink()
        print(f"CHECKSUM MISMATCH for {name}: deleted", file=sys.stderr)
        return False
    tmp.replace(dest)
    return True


def interrupted(key: str = DEFAULT) -> bool:
    """Was the download of this set stopped before its last file? info.json is written when all files are there."""
    folder = data_home() / "models" / key
    return not os.environ.get("AKSARA_MODELS") and folder.is_dir() and not (folder / "info.json").exists()


def fetch_set(key: str = DEFAULT) -> bool:
    """Download a model set to where the package looks for it; True when every checksum matches."""
    rel, folder, ok = RELEASES[key], data_home() / "models" / key, True
    for name, digest in rel["files"].items():
        ok &= fetch(rel["tag"], name, digest, folder / name)
    if ok:
        (folder / "info.json").write_text(json.dumps(rel["info"]) + "\n", encoding="utf-8")
        model_sets.cache_clear()
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default=DEFAULT, choices=sorted(RELEASES))
    ap.add_argument("--real-lines", action="store_true", help="also the scanned Javanese lines (167 MB, for training)")
    ap.add_argument("--checkpoints", action="store_true", help="also the Keras weights to fine-tune (165 MB) -> checkpoints/<set>/")
    a = ap.parse_args()
    rel, ok = RELEASES[a.set], fetch_set(a.set)
    if a.checkpoints:
        for name, (local, digest) in rel.get("checkpoints", {}).items():
            ok &= fetch(rel["tag"], name, digest, data_home() / "checkpoints" / a.set / local)
    if a.real_lines:
        ok &= fetch(REAL_LINES["tag"], REAL_LINES["file"], REAL_LINES["sha256"],
                    data_home() / "data" / "jawa" / "real_lines" / REAL_LINES["file"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
