"""Paths and scoring shared by the evaluators."""
from __future__ import annotations

import json
import os
import sys
import unicodedata
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# NusaAksara (ACL 2025, non-commercial): evaluation only, never training. Fetched by eval/fetch_nusaaksara.py.
DATA = Path(os.environ.get("AKSARA_NUSAAKSARA", ROOT / "data" / "nusaaksara"))
OUT_ROOT = Path(os.environ.get("AKSARA_OUTPUTS", ROOT / "outputs"))
GROUPS_FILE = ROOT / "eval" / "nusaaksara_groups.json"
PRINTED = ("print", "print_bold")

sys.path.insert(0, str(ROOT))
from aksara_ocr import orthography  # noqa: E402
from aksara_ocr.metrics import clean, levenshtein  # noqa: E402


def nusaaksara(script: str) -> list[dict]:
    """Manifest rows of one script, without the rows whose transcription is Latin (label errors)."""
    path = DATA / "manifest.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found: run python eval/fetch_nusaaksara.py first")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [m for m in rows if m["script"] == script
            and sum(c.isascii() and c.isalpha() for c in m["transcription"]) <= 0.3 * max(1, len(m["transcription"]))]


def doc_of(file: str) -> str:
    return Path(file).stem.rsplit("_", 1)[0]  # <Script>_<doc>_<line>.png


@cache
def _groups() -> dict:
    return json.loads(GROUPS_FILE.read_text(encoding="utf-8"))


def nusaaksara_group(script: str, file: str) -> str:
    """'print', 'print_bold', 'handwritten' or 'chart' (eval/nusaaksara_groups.json)."""
    doc = int(doc_of(file).rsplit("_", 1)[1])
    return next((g for g, ids in _groups().get(script, {}).items() if doc in ids), "print")


def norm(script: str, text: str) -> str:
    """What `chars` compares: no whitespace or format characters; Jawa marks in canonical order."""
    t = clean(text)
    return orthography.canonical_sort_jawa(t) if script == "jawa" else t


def literal(text: str) -> str:
    """The text as a person would copy it: NFC, whitespace runs collapsed, ZWNJ/ZWJ kept."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def letters(script: str, text: str) -> str:
    """`norm` without punctuation and symbols: insensitive to punctuation that labels leave out."""
    return "".join(c for c in norm(script, text) if unicodedata.category(c)[0] not in "PS")


def score(script: str, gt: str, pred: str) -> dict:
    """Edit counts of one image under every metric."""
    row = {}
    for key, f in (("", lambda t: norm(script, t)), ("literal_", literal), ("letters_", lambda t: letters(script, t))):
        g, p = f(gt), f(pred)
        row |= {f"{key}edits": levenshtein(g, p), f"{key}n": len(g), f"{key}exact": g == p}
    row["writable"] = orthography.is_valid(script, pred)
    return row


def summarize(rows: list[dict]) -> dict:
    """chars / exact for each metric over some rows (percentages)."""
    out = {"images": len(rows)}
    for key in ("", "literal_", "letters_"):
        n, e = sum(r[f"{key}n"] for r in rows), sum(r[f"{key}edits"] for r in rows)
        out[f"{key}chars"] = 100 * (1 - e / max(n, 1))
        out[f"{key}exact"] = 100 * sum(bool(r[f"{key}exact"]) for r in rows) / max(len(rows), 1)
        out[f"{key}edits"], out[f"{key}n"] = e, n
    return out
