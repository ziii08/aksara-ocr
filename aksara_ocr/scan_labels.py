"""Labels of the scanned lines (`data/<script>/real_lines`): the transcription plus its corrections.

`<split>.jsonl` keeps the volunteers' transcription as it was. `<split>_corrections.jsonl` holds only
the lines that differ, so every change can be seen and undone:

    {"file": "...", "text": "..."}       corrected label
    {"file": "...", "unsure": true}      a place in the picture nobody could read: do not use the line

Validation corrections are made by eye (tools/label_review.py), training corrections by two models
that agree (tools/clean_labels.py).

`<split>_left_out.json` maps the start of file names to the reason why those lines are not used at all: pages whose text
a training book prints as well say little about new text.
"""
from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load(folder: Path, split: str, corrected: bool = True) -> list[dict]:
    """Rows of one split; with `corrected`, the corrections applied and the unsure lines left out.
    The pages of <split>_left_out.json are missing either way."""
    left_out = folder / f"{split}_left_out.json"
    pages = tuple(json.loads(left_out.read_text(encoding="utf-8"))) if left_out.exists() else ()
    rows = [r for r in read_jsonl(folder / f"{split}.jsonl") if not r["file"].startswith(pages)]
    patch = folder / f"{split}_corrections.jsonl"
    if not corrected or not patch.exists():
        return rows
    fixes = {r["file"]: r for r in read_jsonl(patch)}
    return [{**r, **fixes.get(r["file"], {})} for r in rows if not fixes.get(r["file"], {}).get("unsure")]


def write_corrections(path: Path, original: list[dict], corrected: dict[str, str], unsure: set[str]) -> int:
    """Write only what differs from `original`; returns the number of rows written."""
    out = []
    for r in original:
        if r["file"] in unsure:
            out.append({"file": r["file"], "unsure": True})
        elif corrected.get(r["file"], r["text"]) != r["text"]:
            out.append({"file": r["file"], "text": corrected[r["file"]]})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    return len(out)
