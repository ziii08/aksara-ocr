#!/usr/bin/env python3
"""Turn .cache/wikisource/lines into data/jawa/real_lines/{train,val}.jsonl + images.tar

- drops every line whose text also occurs in the NusaAksara test set (consonant skeleton, any
  shared 10-letter run), and whole books in which more than 3% of the lines do
- val = complete books that never appear in training, so val measures unseen type and paper; training
  lines with the same text as a val line, from another book, are dropped
"""
import argparse
import collections
import glob
import io
import json
import random
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "real_lines")]
from build_text_corpus import GRAM, SOURCES, leaks, skeleton, test_grams  # noqa: E402

LINES, OUT = ROOT / ".cache/wikisource/lines", ROOT / "data/jawa/real_lines"
VAL_PER_BOOK = 150
LETTERS = SOURCES["jawa"]["letters"]


def drop_rules(png: bytes) -> bytes:
    """Erase page frames and dark page edges: solid blobs as high as the crop (letters are not solid)."""
    g = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = g.shape
    _, lab, st, _ = cv2.connectedComponentsWithStats((g < 128).astype(np.uint8), connectivity=8)
    x, bw, bh, area = st[:, 0], st[:, 2], st[:, 3], st[:, 4]
    side = (x < 0.12 * w) | (x + bw > 0.88 * w)
    kill = (bh >= 0.95 * h) & (area > 0.62 * bw * bh) & side & (bw < 0.15 * w)
    kill[0] = False
    if not kill.any():
        return png
    g[kill[lab]] = 255
    cols = np.where((g < 128).any(axis=0))[0]
    g = g[:, max(0, cols[0] - 8): cols[-1] + 9]
    return cv2.imencode(".png", g, [cv2.IMWRITE_PNG_BILEVEL, 1, cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes()


def without_twins(train: list[dict], val: list[dict]) -> list[dict]:
    """The training lines that share no run of GRAM letters with a validation line: two books may print the same text."""
    grams = set()
    for r in val:
        s = skeleton(r["text"], LETTERS)
        grams.update(s[i:i + GRAM] for i in range(len(s) - GRAM + 1))
    return [r for r in train if not leaks(r["text"], grams, LETTERS)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("val_books", nargs="?", default="", help="comma-separated book ids for validation")
    ap.add_argument("--max-per-book", type=int, default=0,
                    help="training lines per book (0 = all; V2.5 used 1600). Weighting is REAL_BOOK_CAP at generation")
    ap.add_argument("--new-val", action="store_true",
                    help="draw new validation lines instead of keeping the files of the existing val.jsonl")
    a = ap.parse_args()
    val_books = set(filter(None, a.val_books.split(",")))
    old_val = OUT / "val.jsonl"
    keep_val = None if a.new_val or not old_val.exists() else \
        [json.loads(l)["file"] for l in old_val.read_text(encoding="utf-8").splitlines() if l.strip()]
    books = json.loads((ROOT / ".cache/wikisource/pages/books.json").read_text())
    grams, rnd = test_grams("jawa", LETTERS), random.Random(3)
    rows, bad = collections.defaultdict(list), collections.Counter()
    seen: dict[str, str] = {}
    dup = 0
    for f in sorted(glob.glob(str(LINES / "lines_*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            # a page processed twice (resumed shards) gives the same file again: keep one
            if r["file"] in seen:
                if seen[r["file"]] != r["text"]:
                    sys.exit(f"conflicting labels for {r['file']}: {seen[r['file']]!r} vs {r['text']!r}")
                dup += 1
                continue
            seen[r["file"]] = r["text"]
            b = r["file"].split("/")[0]
            if leaks(r["text"], grams, LETTERS):
                bad[b] += 1
            else:
                rows[b].append(r)
    print(f"duplicates dropped: {dup}")
    out = {"train": [], "val": []}
    for b, rs in sorted(rows.items(), key=lambda t: -len(t[1])):
        share = bad[b] / (bad[b] + len(rs))
        cer = sum(r["cer"] * len(r["text"]) for r in rs) / sum(len(r["text"]) for r in rs)
        use = "drop" if share > 0.03 else "val" if b in val_books else "train"
        print(f"{b} {use:5s} lines {len(rs):5d} test overlap {bad[b]:3d} model disagreement {100 * cer:4.1f}%  {books[b]['name'][:60]}")
        if use == "val" and keep_val is not None:  # the same lines as before, so dev scores stay comparable
            out["val"] += [{"file": r["file"], "text": r["text"]} for r in rs if r["file"] in set(keep_val)]
        elif use != "drop":
            rnd.shuffle(rs)
            n = VAL_PER_BOOK if use == "val" else a.max_per_book or len(rs)
            out[use] += [{"file": r["file"], "text": r["text"]} for r in rs[:n]]
    if keep_val is not None and len(out["val"]) != len(keep_val):
        sys.exit(f"kept {len(out['val'])} of the {len(keep_val)} validation lines: are the val books in the cache?")
    apart = without_twins(out["train"], out["val"])
    print(f"training lines with text of a validation line dropped: {len(out['train']) - len(apart)}")
    out["train"] = apart
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images.tar").unlink(missing_ok=True)  # may be a link to a released archive: never write through it
    with tarfile.open(OUT / "images.tar", "w") as tar:
        for split, rs in out.items():
            rs.sort(key=lambda r: r["file"])
            (OUT / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
            for r in rs:
                data = drop_rules((LINES / r["file"]).read_bytes())
                info = tarfile.TarInfo(r["file"])
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    used = {r["file"].split("/")[0] for rs in out.values() for r in rs}
    (OUT / "attribution.json").write_text(json.dumps({
        "images": "Scans of printed books from Wikimedia Commons (licence per book below), cut into lines, 1 bit, 96 px high.",
        "text": "Proofread transcriptions by Javanese Wikisource contributors, CC BY-SA 4.0, https://jv.wikisource.org",
        "books": {b: {k: books[b][k] for k in ("name", "license", "url")} for b in sorted(used)},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: len(v) for k, v in out.items()}, "images.tar", round((OUT / "images.tar").stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
