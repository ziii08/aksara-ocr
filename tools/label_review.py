#!/usr/bin/env python3
"""Check scanned-line labels against the picture, blind, where OCR models disagree with them.

    python tools/label_review.py items --runs outputs/dev_eval/v25_jawa outputs/dev_eval/v26_jawa
    python tools/label_review.py sheets
    # write one answer per item to outputs/label_review/answers.json: {"17": "A", "18": "?", ...}
    # ("?" unsure, "-" nothing is printed there, "=text" none of the readings but this text)
    python tools/label_review.py apply                 # -> val_corrections.jsonl
    python tools/review_page.py --tailscale            # the unsure ones, one card at a time on a phone

Wikisource transcriptions miss printed commas, medials and stacked letters, so a good model is
often marked wrong. `items` lists every place where a run (eval/dev_eval.py) differs from the label;
`sheets` draws the piece of the scan above the readings in random order (A, B, C), without saying
which one is the label. Give the runs of *all* models you want to compare, otherwise the corrected
labels favour the one that was used. Two kinds of extra items measure the reviewer:
- control: label and models agree, the other reading is made up with a common confusion
- repeat: an item shown twice
Differences that are only dha spelling (U+A99D / U+A9A3) are left as transcribed.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import random
import re
import sys
import tarfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aksara_ocr.scan_labels import read_jsonl, write_corrections  # noqa: E402

OUT = ROOT / "outputs" / "label_review"
DATA = ROOT / "data" / "jawa" / "real_lines"
CLUSTER = re.compile("(?:[\uA984-\uA9B2]\uA9B3?(?:\uA9C0[\uA984-\uA9B2]\uA9B3?)*[\uA9B4-\uA9C0\uA980-\uA983]*|.)", re.S)
CONTEXT = 3  # clusters shown on both sides


def spelling(text: str) -> str:
    return text.replace("\uA99D", "\uA9A3")


def differences(gt: list[str], pred: list[str]) -> list[tuple[int, int, int, int]]:
    ops = difflib.SequenceMatcher(None, gt, pred, autojunk=False).get_opcodes()
    return [op[1:] for op in ops if op[0] != "equal"]


def regions(gt: list[str], preds: list[list[str]]) -> list[tuple[int, int, list[str]]]:
    """(start, end, reading of every model) for the merged places where any model differs from `gt`."""
    diffs = [differences(gt, p) for p in preds]
    spans: list[list[int]] = []
    for i1, i2 in sorted((d[0], d[1]) for ds in diffs for d in ds):
        if spans and i1 <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], i2)
        else:
            spans.append([i1, i2])
    out = []
    for a, b in spans:
        readings = []
        for ds, pred in zip(diffs, preds):
            text, at = "", a
            for i1, i2, j1, j2 in ds:
                if a <= i1 and i2 <= b:
                    text += "".join(gt[at:i1]) + "".join(pred[j1:j2])
                    at = i2
            readings.append(text + "".join(gt[at:b]))
        out.append((a, b, readings))
    return out


def replace_regions(gt: list[str], changes: list[tuple[int, int, str]]) -> str:
    for a, b, text in sorted(changes, reverse=True):
        gt = gt[:a] + [text] + gt[b:]
    return "".join(gt)


def corrupt(piece: str, confusions: list[tuple[str, str]], rnd: random.Random) -> str | None:
    from aksara_ocr import orthography
    for a, b in rnd.sample(confusions, min(60, len(confusions))):
        at = [m.start() for m in re.finditer(re.escape(a), piece)] if a else [len(piece)]
        if at:
            k = rnd.choice(at)
            new = piece[:k] + b + piece[k + len(a):]
            if new and spelling(new) != spelling(piece) and orthography.is_valid("jawa", new):
                return new
    return None


def cmd_items(a) -> None:
    rnd = random.Random(a.seed)
    truth = {r["file"]: r["text"] for r in read_jsonl(a.data)}
    # spaces and line breaks are not transcribed in these labels
    runs = [{r["file"]: "".join(r["pred"].split()) for r in read_jsonl(p / "preds.jsonl")} for p in a.runs]
    items, spelled, clean, pairs = [], 0, [], collections.Counter()
    for file, text in truth.items():
        gt = CLUSTER.findall(text)
        found = regions(gt, [CLUSTER.findall(run[file]) for run in runs])
        for s, e, readings in found:
            label = "".join(gt[s:e])
            options = list(dict.fromkeys([label] + [r for r in readings if spelling(r) != spelling(label)]))
            if len(options) == 1:
                spelled += 1
                continue
            items.append({"kind": "review", "file": file, "start": s, "end": e, "options": options})
            for o in options[1:]:
                if len(label) + len(o) <= 4:
                    pairs[(o, label)] += 1
        busy = {k for s, e, _ in found for k in range(s - 2, e + 3)}
        clean += [(file, k, gt[k]) for k in range(len(gt)) if k not in busy]
    confusions = list(pairs.elements())
    for file, k, piece in rnd.sample(clean, min(len(clean), 6 * a.controls)):
        fake = corrupt(piece, confusions, rnd)
        if fake and sum(i["kind"] == "control" for i in items) < a.controls:
            items.append({"kind": "control", "file": file, "start": k, "end": k + 1, "options": [piece, fake]})
    items += [dict(i, kind="repeat", of=n) for n, i in rnd.sample(list(enumerate(items)), min(a.repeats, len(items)))]
    for n, i in enumerate(items):
        i["of"] = i.get("of", n)
    order = list(range(len(items)))
    rnd.shuffle(order)
    shown = []
    for n in order:
        i = items[n]
        i["key"] = n
        i["shown"] = rnd.sample(range(len(i["options"])), len(i["options"]))
        shown.append(i)
    shown.sort(key=lambda i: len(i["options"]) > 2)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(shown, ensure_ascii=False, indent=0), encoding="utf-8")
    kinds = collections.Counter(i["kind"] for i in shown)
    print(f"{len(shown)} items {dict(kinds)} in {len({i['file'] for i in shown})} lines; {spelled} only dha spelling")


def letter_boxes(image: np.ndarray, model_set: str) -> list[tuple[str, float, float]]:
    from aksara_ocr import pipeline
    r = pipeline.run_pipeline(image, "jawa", model_set, "auto", False, pipeline.DEFAULT_PREP, True)
    return [(c["t"], c["box"][0], c["box"][0] + c["box"][2]) for line in r["lines"] for c in line.get("cells", [])]


def _boxes_job(job: tuple[str, np.ndarray, str]) -> tuple[str, list]:
    return job[0], letter_boxes(job[1], job[2])


def place(gt: list[str], item: dict, image: np.ndarray, cells: list) -> tuple[float, float, int, int]:
    """(left, right, crop start, crop end) of the item in the picture, through the model's own letter positions."""
    left = right = None
    for tag, i1, i2, j1, _ in difflib.SequenceMatcher(None, gt, [t for t, _, _ in cells], autojunk=False).get_opcodes():
        if tag == "equal" and i1 < item["start"]:
            left = cells[j1 + min(i2, item["start"]) - i1 - 1][2]
        if tag == "equal" and i2 > item["end"] and right is None:
            right = cells[j1 + max(i1, item["end"]) - i1][1]
    height, width = image.shape[:2]
    left = 0 if left is None else left
    right = width if right is None else right
    pad = 1.7 * height
    return left, right, int(max(0, left - pad)), int(min(width, right + pad))


def load_images(tar_path: Path, files: set[str]) -> dict[str, np.ndarray]:
    with tarfile.open(tar_path) as tar:
        return {f: cv2.imdecode(np.frombuffer(tar.extractfile(f).read(), np.uint8), cv2.IMREAD_GRAYSCALE) for f in files}


def find_letters(images: dict[str, np.ndarray], model_set: str, workers: int) -> dict[str, list]:
    with Pool(workers) as pool:
        return dict(pool.imap_unordered(_boxes_job, [(f, g, model_set) for f, g in images.items()], chunksize=8))


def cmd_sheets(a) -> None:
    items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))
    truth = {r["file"]: CLUSTER.findall(r["text"]) for r in read_jsonl(a.data)}
    font = ImageFont.truetype(str(ROOT / "data/fonts/jawa/NotoSansJavanese-Regular.ttf"), 30)
    latin = ImageFont.load_default(16)
    images = load_images(a.images, {i["file"] for i in items})
    boxes = find_letters(images, a.set, a.workers)
    width, cols, rows = 485, 4, 8
    for s in range(0, len(items), cols * rows):
        page = items[s: s + cols * rows]
        height = 104 + 47 * max(len(i["options"]) for i in page)
        sheet = Image.new("RGB", (width * cols, height * -(-len(page) // cols)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, item in enumerate(page):
            x, y = (k % cols) * width, (k // cols) * height
            gt, g, cells = truth[item["file"]], images[item["file"]], boxes[item["file"]]
            before, after = "".join(gt[max(0, item["start"] - CONTEXT): item["start"]]), "".join(gt[item["end"]: item["end"] + CONTEXT])
            left, right, c0, c1 = place(gt, item, g, cells)
            crop = Image.fromarray(g[:, c0:c1])
            z = min((width - 14) / crop.width, 88 / crop.height)
            crop = crop.resize((max(1, int(crop.width * z)), max(1, int(crop.height * z))), Image.LANCZOS)
            sheet.paste(crop, (x + 6, y + 10))
            draw.rectangle((x + 6 + (left - c0) * z, y + 3, x + 6 + (right - c0) * z, y + 7), fill="red")
            for n, o in enumerate(item["shown"]):
                yy = y + 98 + 47 * n
                draw.text((x + 3, yy + 8), f"{s + k}{'ABCDEF'[n]}", font=latin, fill="blue")
                draw.text((x + 48, yy), before + item["options"][o] + after or " ", font=font, fill="black")
                u0, u1 = (font.getlength(t) if t else 0 for t in (before, before + item["options"][o]))
                draw.line((x + 48 + u0, yy + 45, x + 48 + max(u1, u0 + 3), yy + 45), fill="red", width=2)
            draw.rectangle((x, y, x + width - 1, y + height - 1), outline="gray")
        sheet.save(OUT / f"sheet_{s // (cols * rows):02d}.png")
    print(f"{-(-len(items) // (cols * rows))} sheets in {OUT}")


def combine(reviews: list[dict[str, str]]) -> dict[str, str]:
    """One answer per item. "?" and "x" (no reading matches) are abstentions; two different answers make it unsure."""
    out = {}
    for n in {n for review in reviews for n in review}:
        given = {review[n] for review in reviews if review.get(n, "?") not in ("?", "x")}
        out[n] = given.pop() if len(given) == 1 else "?"
    return out


def pick(items: list[dict], answers: dict[str, str]) -> dict[int, int | str | None]:
    """item key -> index of the chosen option, a text of the reviewer's own, or None (unsure)."""
    picked: dict[int, int | str | None] = {}
    for n, item in enumerate(items):
        ans = answers.get(str(n), "?")
        if ans in "ABCDEF":
            picked[item["key"]] = item["shown"]["ABCDEF".index(ans)]
        elif ans == "-" or ans.startswith("="):
            text = ans[1:]
            picked[item["key"]] = item["options"].index(text) if text in item["options"] else text
        else:
            picked[item["key"]] = None
    return picked


def cmd_apply(a) -> None:
    items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))
    reviews = [json.loads(path.read_text(encoding="utf-8")) for path in a.answers]
    by = {i["key"]: i for i in items}
    picked = pick(items, reviews[0])  # controls and repeats measure the first reviewer
    control = [picked[k] for k, i in by.items() if i["kind"] == "control"]
    repeat = [(picked[k], picked[i["of"]]) for k, i in by.items() if i["kind"] == "repeat"]
    picked = pick(items, combine(reviews))
    review = {k: picked[k] for k, i in by.items() if i["kind"] == "review"}
    print(f"control: {sum(c == 0 for c in control)} right, {sum(c not in (0, None) for c in control)} wrong, "
          f"{sum(c is None for c in control)} unsure of {len(control)}")
    print(f"repeat: {sum(x == y for x, y in repeat)} same of {len(repeat)}")
    print(f"review: label kept {sum(v == 0 for v in review.values())}, changed "
          f"{sum(v not in (0, None) for v in review.values())}, unsure {sum(v is None for v in review.values())}")
    rows = read_jsonl(a.data)
    changes, unsure = collections.defaultdict(list), set()
    for k, v in review.items():
        i = by[k]
        if v is None:
            unsure.add(i["file"])
        elif v != 0:
            changes[i["file"]].append((i["start"], i["end"], v if isinstance(v, str) else i["options"][v]))
    text = {r["file"]: replace_regions(CLUSTER.findall(r["text"]), changes.get(r["file"], [])) for r in rows}
    write_corrections(a.out, rows, text, unsure)
    print(f"{len(changes)} lines changed, {len(unsure)} lines still hold an unsure place -> {a.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("items")
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="folders of eval/dev_eval.py runs")
    p.add_argument("--controls", type=int, default=40)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=cmd_items)
    p = sub.add_parser("sheets")
    p.add_argument("--images", type=Path, default=DATA / "images.tar")
    p.add_argument("--set", default="v2.5", help="model set used to find the place in the picture")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(run=cmd_sheets)
    p = sub.add_parser("apply")
    p.add_argument("--answers", type=Path, nargs="+", default=[OUT / "answers.json"],
                   help="one file per reviewer, e.g. answers.json answers_human.json (tools/review_page.py)")
    p.add_argument("--out", type=Path, default=DATA / "val_corrections.jsonl")
    p.set_defaults(run=cmd_apply)
    for p in sub.choices.values():
        p.add_argument("--data", type=Path, default=DATA / "val.jsonl")
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
