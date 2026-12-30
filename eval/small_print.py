"""How small and how blurred may print be? Held-out sentences in every font, as a phone sees them.

Each picture holds three lines. `size` is the height of the ink of a line in pixels (letters with their
signs), `blur` the radius of the blur as a share of that height. Uneven light, noise and JPEG are always on.

    python eval/small_print.py --script sunda [--model-set v2.9] [--shard 0/4] [--tag name]
Output : outputs/small_print/<tag>_<script>_<shard>.jsonl; --report <tag> [<tag> ...] prints the table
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aksara_ocr import metrics as ev  # noqa: E402
from aksara_ocr import pipeline as lens  # noqa: E402
from aksara_ocr.scripts import SCRIPTS  # noqa: E402
from eval.common import OUT_ROOT  # noqa: E402
from eval.synthetic_stress import gt_of, load_generator, render, wrap  # noqa: E402

CASES = [(60, 0.02), (32, 0.02), (24, 0.02), (18, 0.02), (14, 0.02), (60, 0.06), (32, 0.06), (60, 0.09), (32, 0.09)]
OUT = OUT_ROOT / "small_print"


def photograph(page: np.ndarray, line_h: float, size: int, blur: float, rng: random.Random) -> np.ndarray:
    k = size / line_h
    img = cv2.resize(page, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), max(0.3, blur * size))
    h, w = img.shape
    img = 50 + img * (150 / 255)  # grey ink on greyish paper
    img *= 0.75 + 0.25 * np.linspace(rng.random(), rng.random(), w)[None, :]
    img += np.random.default_rng(rng.randrange(1 << 30)).normal(0, 4, img.shape)
    data = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 75])[1]
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def pages(script: str, seed: int, shard: str):
    """(font, unseen, ground truth, page, height of a line)"""
    _, gs, vocab = load_generator(script)
    known = set(vocab.label_to_char.values()) | {" "}
    field = "unicode_raw" if SCRIPTS[script].word_spaces else "unicode_continuous"
    sents = []
    for r in gs.load_natural_corpus(script, "test"):
        t = " ".join("".join(c for c in r.get(field) or r.get("unicode") or "" if c in known).split())
        if len(ev.clean(t)) >= 12:
            sents.append(t)
    fonts = [p for p in gs.FONTS_MAP[script] if p.exists()]
    unseen = set(gs.font_split(fonts, "val"))
    i, n = map(int, shard.split("/"))
    for font in sorted(fonts)[i::n]:
        rng = random.Random(f"{seed}{font.name}")
        random.seed(rng.random())
        for _ in range(40):
            text = gs.vary_spelling(script, (" " if SCRIPTS[script].word_spaces else "").join(rng.sample(sents, 3)))
            lines = wrap(script, text, gs, font, 900)[:3]
            if len(lines) == 3 and gs.fonts_covering("".join(lines), [font]):
                break
        else:
            continue
        one = np.where((render([lines[0]], font) < 128).any(axis=1))[0]
        yield font.name, font in unseen, gt_of(script, lines)[0], render(lines, font), float(np.ptp(one) + 1), rng


def report(tags: list[str], script: str) -> None:
    table: dict = defaultdict(dict)
    for tag in tags:
        rows = [json.loads(x) for f in sorted(OUT.glob(f"{tag}_{script}_*.jsonl")) for x in f.open(encoding="utf-8")]
        for case in CASES:
            for group, keep in (("trained", False), ("new", True)):
                rs = [r for r in rows if (r["size"], r["blur"]) == case and r["unseen"] == keep]
                table[case][tag, group] = 100 - 100 * sum(r["ed"] for r in rs) / max(1, sum(len(r["gt"]) for r in rs))
    cols = [(t, g) for t in tags for g in ("trained", "new")]
    print(script, "| size blur |", " | ".join(f"{t} {g}" for t, g in cols))
    for (size, blur), v in table.items():
        print(f"{size:4d} {blur:.2f} |", " | ".join(f"{v[c]:6.2f}" for c in cols))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", choices=list(SCRIPTS), required=True)
    ap.add_argument("--model-set", default=None)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--tag", default="now")
    ap.add_argument("--enlarge", type=float, default=0, help="try: enlarge the photo until lines are this high")
    ap.add_argument("--report", nargs="+")
    a = ap.parse_args()
    if a.report:
        return report(a.report, a.script)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{a.tag}_{a.script}_{a.shard.replace('/', 'of')}.jsonl").open("w", encoding="utf-8") as f:
        for font, unseen, gt, page, line_h, rng in pages(a.script, a.seed, a.shard):
            for size, blur in CASES:
                img = photograph(page, line_h, size, blur, rng)
                if a.enlarge > size:
                    img = cv2.resize(img, None, fx=a.enlarge / size, fy=a.enlarge / size, interpolation=cv2.INTER_CUBIC)
                pred = ev.clean(lens.ocr_image(img, a.script, a.model_set)["text"])
                f.write(json.dumps({"font": font, "unseen": unseen, "size": size, "blur": blur, "gt": gt, "pred": pred,
                                    "ed": ev.levenshtein(gt, pred)}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
