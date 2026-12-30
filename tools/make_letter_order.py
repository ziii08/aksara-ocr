#!/usr/bin/env python3
"""Count which letters follow each other in the training text of each script -> aksara_ocr/letter_order.json.

    python tools/make_letter_order.py [--lines 25000]

Only the Wikisource training text is used, never the validation or test text."""
from __future__ import annotations

import argparse
import collections
import gzip
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aksara_ocr.letter_order import START, TABLE, letters  # noqa: E402
from aksara_ocr.scripts import SCRIPTS  # noqa: E402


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
        with gzip.open(ROOT / "data" / script / "corpus_v2" / "wikisource.jsonl.gz", "rt", encoding="utf-8") as f:
            table[script] = count(json.loads(line)["text"] for line in itertools.islice(f, a.lines))
    TABLE.write_text(json.dumps(table, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(TABLE.relative_to(ROOT), TABLE.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
