"""Development set evaluation: real scanned lines that are not NusaAksara, through the full pipeline.

    python eval/dev_eval.py --script jawa --tag v25                  # 600 validation lines of 4 books
    python eval/dev_eval.py --script jawa --tag v26 --compare outputs/dev_eval/v25_jawa
    python eval/dev_eval.py --script jawa --tag v26 --rescore      # same readings, labels changed

Use this set, not NusaAksara, to choose between variants (decoder settings, preprocessing, checkpoints);
NusaAksara is the held-out test. Reads `data/<script>/real_lines/val.jsonl` with the corrections
made by eye (val_corrections.jsonl; `--original-labels` for the transcription as it was) and the images from
`images.tar` next to it (`python tools/fetch_models.py --real-lines`) or from a folder (`--images`).
Writes outputs/dev_eval/<tag>_<script>/{preds.jsonl, report.md}; the metrics are those of
eval/lens_eval.py, and --compare adds a paired bootstrap over books.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aksara_ocr import pipeline, scan_labels  # noqa: E402
from aksara_ocr.models import default_set  # noqa: E402
from aksara_ocr.scripts import SCRIPTS  # noqa: E402
from eval.common import OUT_ROOT, score, summarize  # noqa: E402


def book_of(file: str) -> str:
    return file.split("/", 1)[0]


def images(source: Path, files: list[str]):
    """(file, grayscale image) for every file, from a tar archive or a folder."""
    if source.is_dir():
        for f in files:
            yield f, cv2.imread(str(source / f), cv2.IMREAD_GRAYSCALE)
        return
    wanted = set(files)
    with tarfile.open(source) as tar:
        for member in tar:
            if member.name in wanted:
                data = np.frombuffer(tar.extractfile(member).read(), np.uint8)
                yield member.name, cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def bootstrap(rows: list[dict], old: dict[str, dict], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    books: dict[str, list[dict]] = {}
    for r in rows:
        if r["file"] in old:
            books.setdefault(book_of(r["file"]), []).append(r)
    keys, rnd = sorted(books), random.Random(seed)

    def delta(sample):
        rs = [r for k in sample for r in books[k]]
        return 100 * sum(old[r["file"]]["edits"] - r["edits"] for r in rs) / max(sum(r["n"] for r in rs), 1)

    diffs = sorted(delta(rnd.choices(keys, k=len(keys))) for _ in range(n))
    return delta(keys), diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--script", choices=list(SCRIPTS), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--set", default=None, help="model set (default: the default set)")
    ap.add_argument("--data", type=Path, help="jsonl with file + text (default: data/<script>/real_lines/val.jsonl)")
    ap.add_argument("--original-labels", action="store_true", help="ignore <data>_corrections.jsonl")
    ap.add_argument("--rescore", action="store_true", help="score the saved readings of --tag again, without the model")
    ap.add_argument("--images", type=Path, help="images.tar or a folder (default: images.tar next to --data)")
    ap.add_argument("--mode", default="auto")
    ap.add_argument("--all-text", action="store_true", help="script filter off")
    ap.add_argument("--no-ortho", action="store_true", help="plain greedy decoding")
    ap.add_argument("--compare", type=Path, help="folder of an earlier run for a paired bootstrap over books")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.set = a.set or default_set()
    data = a.data or ROOT / "data" / a.script / "real_lines" / "val.jsonl"
    source = a.images or data.parent / "images.tar"
    if not data.exists() or not (a.rescore or source.exists()):
        raise SystemExit(f"need {data} and {source} (python tools/fetch_models.py --real-lines)")
    pipeline.ORTHO_DECODE = not a.no_ortho
    truth = scan_labels.load(data.parent, data.stem, not a.original_labels)
    left_out = len(scan_labels.read_jsonl(data)) - len(truth)
    if a.limit:
        truth = truth[: a.limit]
    text = {t["file"]: t["text"] for t in truth}
    out = OUT_ROOT / "dev_eval" / f"{a.tag}_{a.script}"
    out.mkdir(parents=True, exist_ok=True)

    rows, t0 = [], time.time()
    if a.rescore:
        saved = [json.loads(line) for line in (out / "preds.jsonl").read_text(encoding="utf-8").splitlines()]
        rows = [{**r, "gt": text[r["file"]], **score(a.script, text[r["file"]], r["pred"])} for r in saved if r["file"] in text]
    else:
        for file, g in images(source, list(text)):
            r = pipeline.run_pipeline(g, a.script, a.set, a.mode, False, pipeline.DEFAULT_PREP, not a.all_text)
            rows.append({"file": file, "gt": text[file], "pred": r["text"], "lines": len(r["lines"]),
                         **score(a.script, text[file], r["text"])})
    rows.sort(key=lambda r: r["file"])
    if not a.rescore:
        with open(out / "preds.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tot = summarize(rows)
    lines = [f"# Dev eval: {a.script}, {data.relative_to(ROOT) if data.is_relative_to(ROOT) else data}, model set {a.set}, "
             f"orthography decoding {'off' if a.no_ortho else 'on'}",
             "", f"images: {len(rows)} of {len(text)} from {len({book_of(r['file']) for r in rows})} books, "
             f"{time.time() - t0:.0f} s" + (f"; {left_out} lines left out: an unreadable place, or text that is in the training data" if left_out else ""), "",
             f"- chars: **{tot['chars']:.2f}%** ({tot['edits']} edits / {tot['n']})",
             f"- exact: **{tot['exact']:.1f}%**",
             f"- letters (no punctuation): chars {tot['letters_chars']:.2f}%, exact {tot['letters_exact']:.1f}%",
             "", "| book | images | chars | exact |", "|---|---:|---:|---:|"]
    for b in sorted({book_of(r["file"]) for r in rows}):
        s = summarize([r for r in rows if book_of(r["file"]) == b])
        lines.append(f"| {b} | {s['images']} | {s['chars']:.2f}% | {s['exact']:.1f}% |")
    if a.compare:
        old = [json.loads(line) for line in (a.compare / "preds.jsonl").read_text(encoding="utf-8").splitlines()]
        old = {r["file"]: {**r, **score(a.script, text[r["file"]], r["pred"])} for r in old if r["file"] in text}  # same labels
        point, lo, hi = bootstrap(rows, old)
        lines += ["", f"- vs `{a.compare.name}`: chars {point:+.2f} pts (95% CI by book {lo:+.2f} .. {hi:+.2f})"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
