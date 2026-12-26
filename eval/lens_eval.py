"""NusaAksara through the full OCR pipeline (what Lens and the CLI return).

    python eval/lens_eval.py --script jawa --tag v25 [--set v2.5] [--compare outputs/lens_eval/old_jawa]

Writes outputs/lens_eval/<tag>_<script>/{preds.jsonl, report.md}. Metrics:

- chars   : 1 - edits / reference characters, after metrics.clean (no whitespace or format
            characters such as ZWNJ) and, for Jawa, orthography.canonical_sort_jawa. Comparable with
            every report since V2.1.
- exact   : the same normalised strings are equal.
- literal : the text as a person would copy it: NFC, whitespace runs collapsed to one space,
            ZWNJ/ZWJ kept (they decide between a visible pangkon and a pasangan). Jawa models have
            no space class yet, so this is far below `exact` for Jawa.
- writable: share of outputs that orthography.check accepts (no impossible sequences).

--compare adds a paired bootstrap over source documents (lines of one page are not independent):
95% interval of the change in `chars`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import unicodedata
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aksara_ocr import orthography, pipeline  # noqa: E402
from aksara_ocr.metrics import clean, levenshtein  # noqa: E402
from aksara_ocr.models import default_set  # noqa: E402
from eval.common import DATA, OUT_ROOT, nusaaksara  # noqa: E402


def norm(script: str, text: str) -> str:
    t = clean(text)
    return orthography.canonical_sort_jawa(t) if script == "jawa" else t


def literal(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def doc_of(file: str) -> str:
    return Path(file).stem.rsplit("_", 1)[0]  # <Script>_<doc>_<line>.png


def bootstrap(rows: list[dict], old: dict[str, dict], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    docs: dict[str, list[dict]] = {}
    for r in rows:
        if r["file"] in old:
            docs.setdefault(doc_of(r["file"]), []).append(r)
    keys, rnd, diffs = sorted(docs), random.Random(seed), []

    def delta(sample):
        rs = [r for k in sample for r in docs[k]]
        chars = sum(r["n"] for r in rs)
        return 100 * sum(old[r["file"]]["edits"] - r["edits"] for r in rs) / max(chars, 1)

    point = delta(keys)
    for _ in range(n):
        diffs.append(delta(rnd.choices(keys, k=len(keys))))
    diffs.sort()
    return point, diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=None, help="model set (default: the default set)")
    ap.add_argument("--script", choices=["jawa", "sunda"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", default="auto")
    ap.add_argument("--all-text", action="store_true", help="script filter off")
    ap.add_argument("--no-ortho", action="store_true", help="plain greedy decoding (no orthography constraint)")
    ap.add_argument("--auto", action="store_true", help="let the pipeline choose the script (as Lens does by default)")
    ap.add_argument("--no-per-line", action="store_true", help="with --auto: one script for the whole image")
    ap.add_argument("--compare", type=Path, help="folder of an earlier run (preds.jsonl) for a paired bootstrap")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.set = a.set or default_set()
    pipeline.ORTHO_DECODE = not a.no_ortho
    pipeline.PER_LINE_SCRIPT = not a.no_per_line
    man = nusaaksara(a.script)
    if a.limit:
        man = man[: a.limit]
    out = OUT_ROOT / "lens_eval" / f"{a.tag}_{a.script}"
    out.mkdir(parents=True, exist_ok=True)

    rows, t0 = [], time.time()
    for m in man:
        g = cv2.imread(str(DATA / m["file"]), cv2.IMREAD_GRAYSCALE)
        if a.auto:
            r = pipeline.ocr_image(g, "auto", a.set, a.mode, pipeline.DEFAULT_PREP, not a.all_text)
        else:
            r = pipeline.run_pipeline(g, a.script, a.set, a.mode, False, pipeline.DEFAULT_PREP, not a.all_text)
        gt, pred = norm(a.script, m["transcription"]), norm(a.script, r["text"])
        lit_gt, lit_pred = literal(m["transcription"]), literal(r["text"])
        fixed = sum(c.get("orthography_fixed", False) for l in r["lines"] for c in l["chunks"])
        rows.append({"file": m["file"], "gt": m["transcription"], "pred": r["text"], "lines": len(r["lines"]),
                     "edits": levenshtein(gt, pred), "n": len(gt), "exact": gt == pred,
                     "literal_edits": levenshtein(lit_gt, lit_pred), "literal_n": len(lit_gt),
                     "literal_exact": lit_gt == lit_pred, "spaced_exact": lit_gt == lit_pred,
                     "writable": orthography.is_valid(a.script, r["text"]), "ortho_fixed": fixed,
                     "script_read": "+".join(r.get("scripts", [r["script"]]))})
    with open(out / "preds.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n, e = sum(r["n"] for r in rows), sum(r["edits"] for r in rows)
    ln, le = sum(r["literal_n"] for r in rows), sum(r["literal_edits"] for r in rows)
    pct = lambda k: 100 * sum(bool(r[k]) for r in rows) / max(len(rows), 1)  # noqa: E731
    lines = [f"# Lens eval: {a.script}{' (auto)' if a.auto else ''}, model set {a.set}, mode {a.mode}, "
             f"script filter {'off' if a.all_text else 'on'}, "
             f"orthography decoding {'off' if a.no_ortho else 'on'}",
             "", f"images: {len(rows)}, {time.time() - t0:.0f} s", "",
             f"- chars: **{100 * (1 - e / max(n, 1)):.2f}%** ({e} edits / {n})",
             f"- exact: **{pct('exact'):.1f}%** ({sum(r['exact'] for r in rows)}/{len(rows)})",
             f"- literal: chars {100 * (1 - le / max(ln, 1)):.2f}%, exact {pct('literal_exact'):.1f}%",
             f"- writable: {pct('writable'):.1f}% of outputs; lines re-read by the orthography decoder: "
             f"{sum(r['ortho_fixed'] for r in rows)}"]
    if a.auto:
        wrong = sum(r["script_read"] != a.script for r in rows)
        lines.append(f"- script chosen automatically{'' if a.no_per_line else ' per line'}: {wrong} images not read "
                     f"entirely as {a.script}")
    if a.compare:
        old = {json.loads(l)["file"]: json.loads(l) for l in (a.compare / "preds.jsonl").read_text(encoding="utf-8").splitlines()}
        point, lo, hi = bootstrap(rows, old)
        lines.append(f"- vs `{a.compare.name}`: chars {point:+.2f} pts (95% CI by document {lo:+.2f} .. {hi:+.2f})")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
