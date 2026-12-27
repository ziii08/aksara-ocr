#!/usr/bin/env python3
"""Correct scanned-line labels where two OCR models agree against them, with a measured threshold.

    python tools/clean_labels.py score --data data/jawa/real_lines/val.jsonl --out outputs/clean_labels/val.jsonl
    python tools/clean_labels.py calibrate --scores outputs/clean_labels/val.jsonl
    python tools/clean_labels.py score --data data/jawa/real_lines/train.jsonl --out outputs/clean_labels/train.jsonl
    python tools/clean_labels.py apply --scores outputs/clean_labels/train.jsonl --min-gain T

`score` lists the places where every model (`--sets`) gives the same reading and the label another
one, with the gain of each model: log P(line with the model's reading) - log P(line as labelled),
both summed over all CTC paths. A correct label the model merely finds hard has a small gain, a
comma missing from the label a large one. `calibrate` compares with labels checked by hand
(tools/label_review.py) and prints how often the correction is right per threshold; `apply` writes
the changed lines to train_corrections.jsonl. Dha spelling (U+A99D / U+A9A3) is a choice of the transcriber and is never changed.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import tarfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from label_review import CLUSTER, DATA, regions, replace_regions, spelling  # noqa: E402

from aksara_ocr import scan_labels  # noqa: E402
from aksara_ocr.scan_labels import read_jsonl  # noqa: E402

PUNCTUATION = {chr(c) for c in range(0xA9C1, 0xA9CE)}


def ctc_log_prob(log_probs: np.ndarray, ids: list[int], blank: int) -> float:
    """log P(ids) summed over all alignments (forward algorithm)."""
    if not ids:
        return float(log_probs[:, blank].sum())
    ext = np.full(2 * len(ids) + 1, blank)
    ext[1::2] = ids
    skip = np.zeros(len(ext), bool)  # may a path jump over the blank before this symbol?
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    a = np.full(len(ext), -np.inf)
    a[:2] = log_probs[0, ext[:2]]
    for frame in log_probs[1:]:
        step = np.concatenate(([-np.inf], a[:-1]))
        jump = np.where(skip, np.concatenate(([-np.inf, -np.inf], a[:-2])), -np.inf)
        a = np.logaddexp(np.logaddexp(a, step), jump) + frame[ext]
    return float(np.logaddexp(a[-1], a[-2]))


_ocr: list = []


def _start(sets: list[str], script: str) -> None:
    from aksara_ocr.models import get_model
    cv2.setNumThreads(1)
    _ocr[:] = [get_model(s, script) for s in sets]


def _score(job: tuple[str, str, bytes]) -> dict:
    from aksara_ocr import pipeline
    from aksara_ocr.vocab import ScriptVocab
    file, text, raw = job
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    vocab = ScriptVocab(_ocr[0].script)
    gt, readings, logs = CLUSTER.findall(text), [], []
    for ocr in _ocr:
        x = ocr.preprocess(gray).reshape(1, ocr.h, ocr.w, 1).astype(np.float32) / 255.0
        ocr.it.set_tensor(ocr.inp["index"], x)
        ocr.it.invoke()
        probs = ocr.it.get_tensor(ocr.out["index"])[0]
        path, _ = pipeline.read_labels(ocr, probs)
        readings.append(CLUSTER.findall("".join(ocr.to_unicode([ocr.labels[i] for i, _ in path]).split())))
        logs.append(np.log(np.maximum(probs, 1e-12)))

    def log_p(ocr, lp, t: str) -> float:
        index = {label: k for k, label in enumerate(ocr.labels)}
        return ctc_log_prob(lp, [index[label] for label in vocab.text_to_labels(t) if label in index], ocr.blank)

    base = [log_p(o, lp, text) for o, lp in zip(_ocr, logs)]
    places = []
    for a, b, found in regions(gt, readings):
        label = "".join(gt[a:b])
        if len(set(found)) > 1 or spelling(found[0]) == spelling(label):
            continue
        new = replace_regions(gt, [(a, b, found[0])])
        gain = [log_p(o, lp, new) - g for o, lp, g in zip(_ocr, logs, base)]
        places.append({"start": a, "end": b, "label": label, "model": found[0], "gain": [round(g, 2) for g in gain]})
    # what the label costs compared with the free reading, over all differences
    free = [log_p(o, lp, "".join(r)) for o, lp, r in zip(_ocr, logs, readings)]
    return {"file": file, "text": text, "places": places,
            "cost": [round((f - g) / max(len(gt), 1), 3) for f, g in zip(free, base)]}


def cmd_score(a) -> None:
    rows = read_jsonl(a.data)
    part, of = (int(v) for v in a.shard.split("/"))
    rows = rows[part - 1:: of]
    done = {r["file"] for r in read_jsonl(a.out)} if a.out.exists() else set()
    text = {r["file"]: r["text"] for r in rows if r["file"] not in done}
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def jobs():
        with tarfile.open(a.images) as tar:
            for m in tar:
                if m.name in text:
                    yield m.name, text[m.name], tar.extractfile(m).read()

    with a.out.open("a", encoding="utf-8") as f, Pool(a.workers, _start, (a.sets, a.script)) as pool:
        for n, r in enumerate(pool.imap_unordered(_score, jobs(), chunksize=16), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if n % 2000 == 0:
                print(f"{n} / {len(text)}", flush=True)
    print(f"{len(text)} lines scored ({len(done)} were done) -> {a.out}")


def kind(place: dict) -> str:
    old, new = place["label"], place["model"]
    return ("marks" if set(old + new) <= PUNCTUATION else "insert" if not old else "delete" if not new else "replace")


def cmd_calibrate(a) -> None:
    from aksara_ocr.metrics import levenshtein
    truth = {r["file"]: r["text"] for r in scan_labels.load(a.data.parent, a.data.stem)}
    seen = []
    for r in read_jsonl(a.scores):
        if r["file"] not in truth:
            continue
        gt, true = CLUSTER.findall(r["text"]), CLUSTER.findall(spelling(truth[r["file"]]))
        base = levenshtein([spelling(c) for c in gt], true)
        for p in r["places"]:
            new = CLUSTER.findall(spelling(replace_regions(gt, [(p["start"], p["end"], p["model"])])))
            seen.append((min(p["gain"]), base - levenshtein(new, true), kind(p)))
    print(f"{len(seen)} places in checked lines")
    print("| min gain | corrected | right | wrong | no change | right | missed |\n|---:|---:|---:|---:|---:|---:|---:|")
    for t in a.thresholds:
        hit = [s for s in seen if s[0] >= t]
        up, down = sum(s[1] > 0 for s in hit), sum(s[1] < 0 for s in hit)
        print(f"| {t:g} | {len(hit)} | {up} | {down} | {len(hit) - up - down} | {100 * up / max(len(hit), 1):.1f}% "
              f"| {sum(s[1] > 0 for s in seen) - up} |")
    for k in ("marks", "insert", "delete", "replace"):
        some = [s for s in seen if s[2] == k and s[0] >= a.thresholds[len(a.thresholds) // 2]]
        print(f"{k}: {sum(s[1] > 0 for s in some)} right, {sum(s[1] < 0 for s in some)} wrong at {a.thresholds[len(a.thresholds) // 2]:g}")


def cmd_apply(a) -> None:
    from aksara_ocr import orthography
    scores = {r["file"]: r for r in read_jsonl(a.scores)}
    rows, kinds, text, dropped = read_jsonl(a.data), collections.Counter(), {}, set()
    for row in rows:
        r = scores.get(row["file"])
        if r is None:
            raise SystemExit(f"{row['file']} has no score: run `score` first")
        good = [p for p in r["places"] if min(p["gain"]) >= a.min_gain]
        new = replace_regions(CLUSTER.findall(row["text"]), [(p["start"], p["end"], p["model"]) for p in good])
        if good and new and orthography.is_valid(a.script, new):
            kinds.update(kind(p) for p in good)
            text[row["file"]] = new
        elif a.max_cost and min(r["cost"]) > a.max_cost:
            dropped.add(row["file"])  # both models find the label impossible but agree on no other one
    out = a.out or a.data.with_name(f"{a.data.stem}_corrections.jsonl")
    scan_labels.write_corrections(out, rows, text, dropped)
    print(f"{len(text)} of {len(rows)} lines corrected ({sum(kinds.values())} places: {dict(kinds)}), "
          f"{len(dropped)} left out -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("score", help="gain of the models' readings over the label")
    p.add_argument("--data", type=Path, default=DATA / "train.jsonl")
    p.add_argument("--images", type=Path, default=DATA / "images.tar")
    p.add_argument("--sets", nargs="+", default=["v2.5", "v2.6"], help="model sets that must agree")
    p.add_argument("--script", default="jawa")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--shard", default="1/1", help="i/n: score every n-th line, starting at the i-th")
    p.add_argument("--out", type=Path, required=True, help="continues where it stopped if the file exists")
    p.set_defaults(run=cmd_score)
    p = sub.add_parser("calibrate", help="how often a correction is right, per threshold")
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DATA / "val.jsonl")
    p.add_argument("--thresholds", type=float, nargs="+", default=[0, 1, 2, 3, 4, 6, 8, 10])
    p.set_defaults(run=cmd_calibrate)
    p = sub.add_parser("apply", help="write the corrected labels")
    p.add_argument("--data", type=Path, default=DATA / "train.jsonl")
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--min-gain", type=float, required=True, help="smallest gain of the least convinced model")
    p.add_argument("--max-cost", type=float, default=0, help="drop lines whose label costs more per letter (0 = keep)")
    p.add_argument("--script", default="jawa")
    p.add_argument("--out", type=Path, help="default: <data>_corrections.jsonl")
    p.set_defaults(run=cmd_apply)
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
