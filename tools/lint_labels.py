#!/usr/bin/env python3
"""Check training text against the writing rules (aksara_ocr.orthography.check).

A label that no font can draw without a dotted circle teaches the model something no image
shows. Run after changing a corpus, the generator or the scan line builder:

    python tools/lint_labels.py                      # corpora + scanned lines, both scripts
    python tools/lint_labels.py --dataset data/dataset/jawa --script jawa   # a generated dataset

Exit code 1 when the share of invalid texts is above --max-invalid. The default is 2% for the
source corpora, which keep the typos of their sources (the generator drops those texts), and
0.5% for a generated dataset.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aksara_ocr.orthography import Report  # noqa: E402
from aksara_ocr.scripts import SCRIPTS  # noqa: E402
from aksara_ocr.vocab import ScriptVocab  # noqa: E402

FIELDS = ("unicode_continuous", "unicode_raw", "unicode", "text")


def jsonl(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                yield i, json.loads(line)


def sources(script: str):
    base = ROOT / "data" / script
    for path in sorted(base.glob("corpus_v2/*.jsonl*")) + sorted(base.glob("real_lines/*.jsonl")):
        if path.name.startswith("rejected"):
            continue
        yield path, ((f"{path.name}:{i}", next((r[k] for k in FIELDS if r.get(k)), "")) for i, r in jsonl(path))


def dataset(path: Path, script: str):
    vocab = ScriptVocab(script)
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    for split, rows in meta.items():
        yield Path(f"{path.name}/{split}"), ((r["filename"], "".join(vocab.label_to_char[l] for l in r["labels"])) for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--script", choices=list(SCRIPTS), action="append")
    ap.add_argument("--dataset", type=Path, help="a generated dataset folder (metadata.json)")
    ap.add_argument("--max-invalid", type=float, help="allowed share of invalid texts (default 0.02, 0.005 with --dataset)")
    a = ap.parse_args()
    if a.max_invalid is None:
        a.max_invalid = 0.005 if a.dataset else 0.02
    scripts = a.script or list(SCRIPTS)
    worst = 0.0
    for script in scripts:
        groups = dataset(a.dataset, script) if a.dataset else sources(script)
        for path, texts in groups:
            rep = Report()
            for ref, text in texts:
                rep.add(script, text, ref)
            share = rep.invalid / max(rep.texts, 1)
            worst = max(worst, share)
            print(f"{script} {path.name}: {rep.invalid}/{rep.texts} invalid ({100 * share:.2f}%)"
                  + (f"  {rep.rules}" if rep.rules else ""))
            for rule, ex in rep.examples.items():
                for ref, cluster, context in ex[:2]:
                    print(f"    {rule}: {cluster!r} in {context!r} ({ref})")
    return 1 if worst > a.max_invalid else 0


if __name__ == "__main__":
    sys.exit(main())
