"""Do the letters of a reading follow each other as they do in real text?

Scripts that share letter shapes (Javanese and Balinese) are read with nearly the same confidence by both
models, but the reading of the wrong model is mostly not a word: letters follow each other that never do in
that language. The table counts pairs of letters in the training text (tools/make_letter_order.py)."""
from __future__ import annotations

import json
import math
import unicodedata
from functools import cache
from pathlib import Path

TABLE = Path(__file__).with_name("letter_order.json")
START = "^"
SMOOTHING = 8.0  # a pair is trusted over the single letter once its first letter was seen about this often


def letters(text: str) -> str:
    return "".join(unicodedata.normalize("NFD", text).split())


@cache
def _counts(script: str) -> tuple[dict[str, int], dict[str, int], dict[str, int]] | None:
    """Letters, pairs, and how often each letter starts a pair."""
    table = json.loads(TABLE.read_text(encoding="utf-8")).get(script)
    if table is None:
        return None
    single: dict[str, int] = {}
    pairs: dict[str, int] = {}
    first: dict[str, int] = {}
    for a, row in table.items():
        for b, n in row.items():
            pairs[a + b] = n
            first[a] = first.get(a, 0) + n
            single[b] = single.get(b, 0) + n
    return single, pairs, first


def likelihood(script: str, lines: list[str]) -> float | None:
    """Mean natural log of the chance of each letter given the one before it (about -2.5 for real text, lower
    for nonsense); None without letters or without a table for the script."""
    counts = _counts(script)
    lines = [line for line in map(letters, lines) if line]
    if counts is None or not lines:
        return None
    single, pairs, first = counts
    total, kinds = sum(single.values()), len(single)
    log_chance = 0.0
    for line in lines:
        for a, b in zip(START + line, line):
            alone = (single.get(b, 0) + 0.5) / (total + kinds)
            log_chance += math.log((pairs.get(a + b, 0) + SMOOTHING * alone) / (first.get(a, 0) + SMOOTHING))
    return log_chance / sum(map(len, lines))
