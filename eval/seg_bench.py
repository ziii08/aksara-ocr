"""Line segmentation benchmark (no OCR, fast): tightly set paragraphs of 1-12 lines, short last
line, train + unseen fonts, clean and phone-photo conditions. A page is right when the pipeline
finds exactly as many lines as were drawn and (clean pages) each found line holds exactly one
drawn line's centre.

    python eval/seg_bench.py --script jawa [--n 120] [--seed 3]
    python eval/seg_bench.py --script jawa --save DIR   # keep the pages + truth
Also checks single lines never get split: NusaAksara crops (--nusa) must keep their line count.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aksara_ocr.scripts import SCRIPTS  # noqa: E402
from eval import synthetic_stress as st  # noqa: E402
from eval.common import DATA  # noqa: E402

lens = st.lens
ev = st.ev
PREP = ("focus", "frame", "dots", "light")


def render(lines: list[str], font_path: Path, px: int, gap_f: float) -> tuple[np.ndarray, list[float]]:
    font = ImageFont.truetype(str(font_path), px, layout_engine=ImageFont.Layout.RAQM)
    pad = 30
    boxes = [font.getbbox(t) for t in lines]
    top, bot = min(b[1] for b in boxes), max(b[3] for b in boxes)
    line_h = bot - top
    pitch = max(int(line_h * 0.55), int(line_h + gap_f * px))
    w = max(b[2] - min(0, b[0]) for b in boxes) + 2 * pad
    h = (len(lines) - 1) * pitch + line_h + 2 * pad
    img = Image.new("L", (int(w), int(h)), 255)
    d = ImageDraw.Draw(img)
    centres = []
    for i, (t, b) in enumerate(zip(lines, boxes)):
        y = pad + i * pitch
        d.text((pad - min(0, b[0]), y - top), t, font=font, fill=0)
        centres.append(y + line_h / 2)
    return np.array(img), centres


def photo(img: np.ndarray, rng: random.Random) -> np.ndarray:
    return st.degrade(img, "photo", rng)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", choices=list(SCRIPTS), required=True)
    ap.add_argument("--n", type=int, default=120, help="pages")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--load", type=Path, help="evaluate pages saved earlier with --save")
    ap.add_argument("--nusa", action="store_true", help="also count NusaAksara crops that get split")
    a = ap.parse_args()
    pages = []
    if a.load:
        for m in json.loads((a.load / "pages.json").read_text()):
            m["img"] = cv2.imread(str(a.load / m["file"]), cv2.IMREAD_GRAYSCALE)
            pages.append(m)
    else:
        rng = random.Random(a.seed)
        random.seed(a.seed)
        repo, gs, vocab = st.load_generator(a.script)
        chars = set(vocab.label_to_char.values()) | {" "}
        field = "unicode_raw" if SCRIPTS[a.script].word_spaces else "unicode_continuous"
        sents = [" ".join("".join(c for c in (r.get(field) or "") if c in chars).split())
                 for r in gs.load_natural_corpus(a.script, "test")]
        sents = [s for s in sents if len(s) >= 12]
        fonts_all = [p for p in gs.FONTS_MAP[a.script] if p.exists()]
        fonts = gs.font_split(fonts_all, "train") + gs.font_split(fonts_all, "val")
        while len(pages) < a.n:
            n = rng.choice([1, 2, 3, 5, 6, 8, 10, 12])
            font = rng.choice(fonts)
            px = rng.choice([24, 30, 38])
            width = rng.randint(14, 30) * px
            para = (" " if SCRIPTS[a.script].word_spaces else "").join(rng.sample(sents, 8))
            lines = st.wrap(a.script, para, gs, font, width)
            if len(lines) < n + 1:
                continue
            lines = lines[:n]
            if n > 1:  # last line of a paragraph is usually short
                last = lines[-1]
                cut = max(3, int(len(last) * rng.uniform(0.2, 0.9)))
                lines[-1] = last[:cut].rstrip()
            if not gs.fonts_covering("".join(lines), [font]):
                continue
            gap_f = rng.choice([-0.3, -0.15, 0.0, 0.15, 0.4])
            img, centres = render(lines, font, px, gap_f)
            cond = rng.choice(["clean", "clean", "photo"])
            if cond == "photo":
                img = photo(img, rng)
            pages.append({"img": img, "n": n, "centres": centres, "cond": cond, "font": font.name,
                          "gap": gap_f, "px": px})
        if a.save:
            a.save.mkdir(parents=True, exist_ok=True)
            meta = []
            for i, p in enumerate(pages):
                f = f"{i:04d}.png"
                cv2.imwrite(str(a.save / f), p["img"])
                meta.append({k: v for k, v in p.items() if k != "img"} | {"file": f})
            (a.save / "pages.json").write_text(json.dumps(meta, indent=0))

    ok_n, by_n, by_gap, by_cond, bad = 0, defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), \
        defaultdict(lambda: [0, 0]), []
    for i, p in enumerate(pages):
        (g, fx, fy, _), _ = lens.prepare(p["img"], PREP)
        spans = [(a0 + fy, b0 + fy) for a0, b0 in lens.find_lines(g, "auto")]
        good = len(spans) == p["n"]
        if good and p["cond"] == "clean":
            good = all(sum(a0 <= c < b0 for c in p["centres"]) >= 1 for a0, b0 in spans) and \
                all(sum(a0 <= c < b0 for a0, b0 in spans) >= 1 for c in p["centres"])
        ok_n += good
        for d, k in ((by_n, p["n"]), (by_gap, p["gap"]), (by_cond, p["cond"])):
            d[k][0] += good
            d[k][1] += 1
        if not good:
            bad.append((i, p["n"], len(spans), p["font"], p["gap"], p["cond"]))
    print(f"{a.script}: {ok_n}/{len(pages)} pages with the right lines")
    print("  by lines:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_n.items())})
    print("  by gap  :", {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_gap.items())})
    print("  by cond :", {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_cond.items())})
    print("  wrong   :", bad[:25])
    if a.nusa:
        man = [json.loads(l) for l in (DATA / "manifest.jsonl").read_text().splitlines() if l.strip()]
        man = [m for m in man if m["script"] == a.script]
        split = 0
        for m in man:
            g = cv2.imread(str(DATA / m["file"]), cv2.IMREAD_GRAYSCALE)
            (g, *_), _ = lens.prepare(g, PREP)
            split += len(lens.find_lines(g, "auto")) > 1
        print(f"  NusaAksara {a.script} crops split into >1 line: {split}/{len(man)}")


if __name__ == "__main__":
    main()
