"""Command line OCR:  aksara-ocr IMAGE [IMAGE ...] [--script auto|jawa|sunda|bali] [--json]

`python -m aksara_ocr` is the same. The first run downloads the models when there are none."""
from __future__ import annotations

import argparse
import json
import sys

import cv2

from . import download, pipeline
from .models import available_sets, default_set
from .scripts import SCRIPTS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="aksara-ocr", description="Read Javanese, Sundanese and Balinese script in images.")
    ap.add_argument("images", nargs="*", help="image files (photo, screenshot, scan)")
    ap.add_argument("--script", default="auto", choices=["auto", *SCRIPTS])
    ap.add_argument("--set", default=None, help="model set (see --list-sets)")
    ap.add_argument("--all-text", action="store_true", help="keep lines that look like Latin/other text")
    ap.add_argument("--json", action="store_true", help="print the full result (lines, boxes, confidences) as JSON")
    ap.add_argument("--list-sets", action="store_true", help="list the model sets found and exit")
    ap.add_argument("--download", action="store_true", help="download the released models (16 MB) and exit if no image is given")
    a = ap.parse_args(argv)
    if a.download or (a.images and (not available_sets() or not a.set and download.interrupted())):
        if not download.fetch_set():
            return 1
        if not a.images and not a.list_sets:
            return 0
    if a.list_sets:
        for s in available_sets():
            print(f"{s['key']:16} {'/'.join(s['scripts']):11} {s['label']}")
        return 0
    if not a.images:
        ap.error("give at least one image")
    set_key = a.set or default_set()
    status = 0
    for path in a.images:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"{path}: cannot read image", file=sys.stderr)
            status = 1
            continue
        res = pipeline.ocr_image(gray, a.script, set_key, only_aksara=not a.all_text)
        if a.json:
            print(json.dumps({"file": path, **res}, ensure_ascii=False))
        else:
            if len(a.images) > 1:
                print(f"== {path} ({res['script']}, {res['conf']:.0%})")
            print(res["text"])
    return status


if __name__ == "__main__":
    sys.exit(main())
