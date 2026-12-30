#!/usr/bin/env python3
"""Download the corrections visitors sent (receiver/) in the form Lens saves its own.

    python tools/fetch_corrections.py             # new ones -> outputs/received/
    python tools/export_corrections.py --src outputs/received --out outputs/received/lines

Uses `npx wrangler@4`, logged in to the Cloudflare account of the receiver. Nothing is deleted there: entries
expire by themselves. What arrives was written by strangers, so every entry is checked, and you look at the photos
before using them.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lens")]
from server import pair_lines  # noqa: E402

from aksara_ocr.scripts import SCRIPTS  # noqa: E402

KEY = re.compile(r"\d{4}-\d\d-\d\d-[0-9a-f]{8}")


def wrangler(*args: str) -> bytes:
    return subprocess.run(["npx", "wrangler@4", "kv", "key", *args, "--binding", "CORRECTIONS", "--remote"],
                          cwd=ROOT / "receiver", check=True, stdout=subprocess.PIPE).stdout


def unpack(value: bytes) -> tuple[dict, bytes]:
    """The entry and its photo; ValueError when either cannot be used."""
    head, _, photo = value.partition(b"\n")
    e = json.loads(head)
    if not KEY.fullmatch(e["id"]) or e["script"] not in SCRIPTS:
        raise ValueError("not an entry of the receiver")
    if cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_GRAYSCALE) is None:
        raise ValueError("the photo cannot be read")
    truth = str(e["truth"])
    return {"time": e["time"], "image": f"{e['id']}.jpg", "script": e["script"], "model_set": e["model_set"], "crop": None,
            "read": e["read"], "truth": truth, "edited": truth.strip() != e["read"].strip(),
            "lines": pair_lines(e["lines"], truth)}, photo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "received")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    keys = [k["name"] for k in json.loads(wrangler("list"))]
    new = [k for k in keys if KEY.fullmatch(k) and not (a.out / f"{k}.jpg").exists()]
    with (a.out / "corrections.jsonl").open("a", encoding="utf-8") as log:
        for k in new:
            try:
                entry, photo = unpack(wrangler("get", k))
            except (ValueError, KeyError, TypeError) as e:
                print(f"{k}: left out ({e})")
                continue
            (a.out / entry["image"]).write_bytes(photo)
            log.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"{k}: {entry['script']}, {len(entry['lines'] or [])} lines{', corrected' if entry['edited'] else ''}")
    print(f"{len(keys)} in the store, {len(new)} new -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
