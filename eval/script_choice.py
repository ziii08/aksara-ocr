#!/usr/bin/env python3
"""Does script "auto" choose the right script? Test sentences and single words of every script, rendered cleanly.

    python eval/script_choice.py [--set v3.0] [--per-script 120] [--seed 1]"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aksara_ocr import pipeline  # noqa: E402
from aksara_ocr.models import default_set, model_sets  # noqa: E402
from aksara_ocr.scripts import SCRIPTS  # noqa: E402


def piece(text: str, script: str, word: bool, rnd: random.Random) -> str:
    if SCRIPTS[script].word_spaces:
        words = text.split()
        n = rnd.randint(1, 2) if word else rnd.randint(3, 6)
        at = rnd.randint(0, max(0, len(words) - n))
        return " ".join(words[at: at + n])
    return text[: rnd.randint(3, 7) if word else rnd.randint(12, 30)]


def choose(job: tuple[str, str, int, int]) -> list[tuple[str, str, str | None, str]]:
    from training import generate_sequence as gs
    from training import realistic

    key, script, count, seed = job
    rnd = random.Random(seed)
    random.seed(seed)
    np.random.seed(seed)
    rows = [json.loads(line) for line in open(ROOT / "data" / script / "corpus_v2" / "test.jsonl", encoding="utf-8")]
    texts = [t for r in rows if (t := r.get("unicode_continuous") or r.get("unicode") or r.get("text"))]
    fonts = [p for p in gs.FONTS_MAP[script] if p.exists() and not p.name.startswith((gs.LEGACY_PREFIX, gs.VARIANT_PREFIX))]
    out = []
    while len(out) < count:
        word = len(out) % 3 > 0
        text = piece(rnd.choice(texts), script, word, rnd)
        covering = gs.fonts_covering(text, fonts) if text else []
        if not covering:
            continue
        font = rnd.choice(covering)
        image = np.pad(255 - realistic._draw(text, str(font), rnd.randint(44, 72), 0.0, 1.0), 24, constant_values=255)
        res = pipeline.ocr_image(image, "auto", key)
        out.append((script, "word" if word else "sentence", res["script"] if res["text"] else None, f"{font.name}: {text}"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default=None, help="model set (default: the default set)")
    ap.add_argument("--per-script", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    ap.add_argument("--show", action="store_true", help="print the wrong ones")
    a = ap.parse_args()
    key = a.set or default_set()
    step = 20
    jobs = [(key, s, min(step, a.per_script - first), a.seed * 1000 + first)
            for s in model_sets()[key]["scripts"] for first in range(0, a.per_script, step)]
    right: collections.Counter = collections.Counter()
    total: collections.Counter = collections.Counter()
    with multiprocessing.get_context("spawn").Pool(a.workers) as pool:
        for rows in pool.imap(choose, jobs):
            for script, kind, got, what in rows:
                total[script, kind] += 1
                right[script, kind] += got == script
                if a.show and got != script:
                    print(f"  {script} read as {got}: {what}")
    for script in dict.fromkeys(s for s, _ in total):
        print(f"{key} {script}: " + ", ".join(f"{right[script, k]} of {total[script, k]} {k}s" for k in ("sentence", "word")))
    print(f"{key} all: {sum(right.values())} of {sum(total.values())} right ({100 * sum(right.values()) / sum(total.values()):.1f}%)")


if __name__ == "__main__":
    main()
