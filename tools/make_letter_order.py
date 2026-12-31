#!/usr/bin/env python3
"""Count which letters follow each other in the training text of each script -> aksara_ocr/letter_order.json.

    python tools/make_letter_order.py [--lines 25000]

Only the Wikisource text that models are trained on is used: no work of the validation or test text, and nothing that
shares a run of letters with the scanned validation lines (training/generate_sequence.py, load_wikisource)."""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aksara_ocr.letter_order import START, TABLE, letters  # noqa: E402
from aksara_ocr.scripts import SCRIPTS  # noqa: E402
from training.generate_sequence import load_wikisource  # noqa: E402


def count(texts) -> dict[str, dict[str, int]]:
    pairs: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for text in texts:
        text = letters(text)
        for a, b in zip(START + text, text):
            pairs[a][b] += 1
    return {a: dict(sorted(row.items())) for a, row in sorted(pairs.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lines", type=int, default=25_000, help="text lines per script")
    a = ap.parse_args()
    table = {}
    for script in SCRIPTS:
        table[script] = count(row["unicode"] for row in load_wikisource(script, "train")[:a.lines])
    TABLE.write_text(json.dumps(table, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(TABLE.relative_to(ROOT), TABLE.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
