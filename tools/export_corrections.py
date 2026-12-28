#!/usr/bin/env python3
"""Turn the corrections saved in Aksara Lens ("Simpan koreksi") into line images with their text.

    python tools/export_corrections.py                       # -> outputs/lens_corrections/lines/<script>/
    python eval/dev_eval.py --script sunda --tag v25 \\
        --data outputs/lens_corrections/lines/sunda/lines.jsonl --images outputs/lens_corrections/lines/sunda

Each saved image whose text has one line per line that was read gives one crop per line (the box
the pipeline found, padded) and a row {"file", "text", "read", "edited"}. The latest save of an
image wins. Lines whose text breaks the writing rules are reported and left out.

These are your own photos: they stay in outputs/ (git-ignored). Use them to measure the OCR on what
you actually read; whether to train on them is your call (mind the rights of what was photographed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aksara_ocr import orthography  # noqa: E402

SRC = ROOT / "outputs" / "lens_corrections"


def load_gray(path: Path) -> np.ndarray | None:
    """Upright grayscale (EXIF orientation applied), transparent pixels on white, as Lens reads it."""
    raw = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        return cv2.cvtColor((img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)


def crop(gray: np.ndarray, box: list[int], pad: float = 0.2, turn: float = 0.0) -> np.ndarray:
    """The part of the photo in the box; turn: how far (degrees clockwise) the box is turned about its centre."""
    x, y, w, h = box
    if turn:
        p = int(round(pad * h))
        m = cv2.getRotationMatrix2D((x + w / 2, y + h / 2), turn, 1.0)
        m[:, 2] += p - x, p - y
        return cv2.warpAffine(gray, m, (w + 2 * p, h + 2 * p), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    p = int(round(pad * h))
    return gray[max(0, y - p): min(gray.shape[0], y + h + p), max(0, x - p): min(gray.shape[1], x + w + p)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=SRC / "lines")
    a = ap.parse_args()
    log = a.src / "corrections.jsonl"
    if not log.exists():
        raise SystemExit(f"{log} not found: save a correction in Lens first")
    latest: dict[str, dict] = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            latest[e["image"]] = e
    counts: dict[str, list[int]] = {}
    rows: dict[str, list[dict]] = {}
    for name, e in sorted(latest.items()):
        script, c = e["script"], counts.setdefault(e["script"], [0, 0, 0])
        if not e.get("lines"):
            c[2] += 1
            continue
        gray = load_gray(a.src / name)
        if gray is None:
            print(f"unreadable: {name}")
            continue
        (a.out / script).mkdir(parents=True, exist_ok=True)
        for i, ln in enumerate(e["lines"]):
            if not ln["truth"]:
                continue
            issues = orthography.check(script, ln["truth"])
            if issues:
                print(f"left out {name} line {i + 1}: {issues[0]}")
                c[1] += 1
                continue
            file = f"{Path(name).stem}_{i:02d}.png"
            cv2.imwrite(str(a.out / script / file), crop(gray, ln["box"], turn=ln.get("turn", 0.0)))
            rows.setdefault(script, []).append({"file": file, "text": ln["truth"], "read": ln["read"],
                                                "edited": ln["truth"] != ln["read"]})
            c[0] += 1
    for script, rs in rows.items():
        with open(a.out / script / "lines.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for script, (kept, bad, unpaired) in sorted(counts.items()):
        edited = sum(r["edited"] for r in rows.get(script, []))
        print(f"{script}: {kept} lines ({edited} corrected) -> {a.out / script}; "
              f"{bad} left out (writing rules), {unpaired} images without line pairing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
