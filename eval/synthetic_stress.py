"""Synthetic stress test: render held-out corpus sentences with every font, short / long line /
multi-line paragraph, clean and degraded, run the Aksara Lens pipeline, compare to ground truth.

Text   : corpus_v2 test split (Latin -> aksara via the apps' own transliterators; never trained on)
Fonts  : the training repo's fonts, split exactly like generate_sequence.font_split:
         'train' fonts (seen in training) vs 'val' fonts (held out = unseen by the model)
Layout : short (4-12 chars), line (one full sentence), para (3-5 sentences wrapped into lines)
Cond.  : clean | photo (blur, shading, noise, JPEG, 2 deg tilt) | edge (dark bars at the image edges)
         | screen (page on a dark surround with Latin UI text, then photo degradations)

    python eval/synthetic_stress.py --script jawa
    python eval/synthetic_stress.py --script sunda
Output : outputs/synthetic_stress/<script>/{report.md, rows.jsonl, examples/*.png}
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aksara_ocr import metrics as ev  # noqa: E402
from aksara_ocr import orthography  # noqa: E402
from aksara_ocr import pipeline as lens  # noqa: E402
from aksara_ocr.models import default_set  # noqa: E402
from aksara_ocr.scripts import SCRIPTS  # noqa: E402
from eval.common import OUT_ROOT  # noqa: E402

FONT_PX = 44
MAX_LINE_PX = 1100


def load_generator(script: str):
    from aksara_ocr.vocab import ScriptVocab
    from training import generate_sequence as gs
    return ROOT, gs, ScriptVocab(script)


def render(text_lines: list[str], font_path: Path) -> np.ndarray:
    font = ImageFont.truetype(str(font_path), FONT_PX, layout_engine=ImageFont.Layout.RAQM)
    pad, gap = 40, int(FONT_PX * 1.25)
    boxes = [font.getbbox(t) for t in text_lines]
    w = max(b[2] - min(0, b[0]) for b in boxes) + 2 * pad
    line_h = max(b[3] - min(0, b[1]) for b in boxes)
    h = len(text_lines) * line_h + (len(text_lines) - 1) * gap + 2 * pad
    img = Image.new("L", (int(w), int(h)), 255)
    d = ImageDraw.Draw(img)
    y = pad
    for t, b in zip(text_lines, boxes):
        d.text((pad - min(0, b[0]), y - min(0, b[1])), t, font=font, fill=0)
        y += line_h + gap
    return np.array(img)


def degrade(img: np.ndarray, cond: str, rng: random.Random) -> np.ndarray:
    if cond == "clean":
        return img
    h, w = img.shape
    if cond == "screen":  # photo of a screen: page on a big dark surround with UI text, shading, blur
        H, W = int(h * 1.6) + 80, int(w * 1.25) + 80
        canvas = np.full((H, W), 28, np.uint8)
        y0, x0 = (H - h) // 2 + rng.randint(-20, 20), (W - w) // 2 + rng.randint(-20, 20)
        canvas[y0:y0 + h, x0:x0 + w] = (img.astype(np.float32) * 0.9 + 15).astype(np.uint8)
        cv2.putText(canvas, "Wikikamus - Wiktionary", (x0, max(30, y0 - 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 200, 2)
        cv2.putText(canvas, "12/21/2026 07:57", (W - 260, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 230, 2)
        return degrade(canvas, "photo", rng)
    if cond == "edge":
        out = img.copy()
        out[:, : max(6, w // 40)] = 30
        out[:, -max(5, w // 50):] = 30
        return out
    # photo: tilt, shading, blur, noise, jpeg
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-2, 2), 1)
    out = cv2.warpAffine(img, m, (w, h), borderValue=255).astype(np.float32)
    xx = np.linspace(0, 1, w)[None, :]
    yy = np.linspace(0, 1, h)[:, None]
    out *= 0.6 + 0.4 * (rng.random() * xx + (1 - rng.random()) * yy) / 1.0
    out = cv2.GaussianBlur(out, (5, 5), rng.uniform(0.8, 1.6))
    out += np.random.default_rng(rng.randrange(1 << 30)).normal(0, 7, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 55])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def wrap(script: str, text: str, gs, font_path: Path, max_px: int) -> list[str]:
    font = ImageFont.truetype(str(font_path), FONT_PX, layout_engine=ImageFont.Layout.RAQM)
    if script == "sunda":
        units, sep = text.split(), " "
    else:  # Jawa has no spaces: break only at syllable starts
        starts = gs._jawa_syllable_starts(text) + [len(text)]
        units, sep = [text[a:b] for a, b in zip(starts, starts[1:]) if a < b], ""
    lines, cur = [], ""
    for u in units:
        cand = cur + (sep if cur else "") + u
        if cur and font.getlength(cand) > max_px:
            lines.append(cur)
            cur = u
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def gt_of(script: str, lines: list[str]) -> tuple[str, str]:
    """(no-space GT for CER, spaced GT for Sunda word-space check)"""
    joined = ("" if script == "jawa" else " ").join(lines)
    nospace = ev.clean(joined)
    if script == "jawa":
        nospace = orthography.canonical_sort_jawa(nospace)
    return nospace, " ".join(joined.split())


def edge_insertions(gt: str, pred: str) -> int:
    pairs = ev.align(gt, pred)
    n = 0
    for g, _ in pairs:
        if g is not None:
            break
        n += 1
    for g, _ in reversed(pairs):
        if g is not None:
            break
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", choices=list(SCRIPTS), required=True)
    ap.add_argument("--model-set", default=None, help="default: the default model set")
    ap.add_argument("--script-auto", action="store_true", help="let the pipeline pick the script, as Lens does by default")
    ap.add_argument("--mode", default="app", choices=["app", "line", "auto"])
    ap.add_argument("--per-font", type=int, default=2, help="texts per font x layout x condition")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--prep", default="", help="comma list of Lens cleanup steps: frame,light")
    ap.add_argument("--tag", default="", help="suffix for the output folder")
    ap.add_argument("--varied", action="store_true",
                    help="swap in letters missing from NusaX (pepet, dda, murda / é) like the V2.3 generator")
    ap.add_argument("--aspect", type=float, default=0, help="mode auto: cut lines wider than this x ink height")
    ap.add_argument("--dump", type=Path, help="only save the test images + labels here, do not run a model")
    ap.add_argument("--shard", default="0/1", help="i/n: only every n-th font, to run shards in parallel")
    ap.add_argument("--fonts", default="", help="only fonts whose file name contains this, e.g. legacy_")
    a = ap.parse_args()
    if a.aspect:
        lens.MAX_LINE_ASPECT = a.aspect
    shard_i, shard_n = map(int, a.shard.split("/"))
    if not features.check("raqm"):
        sys.exit("Pillow without Raqm cannot shape aksara correctly")
    rng = random.Random(a.seed)
    random.seed(a.seed)  # generate_sequence helpers (crop_continuous_jawa) use the global RNG
    prep = tuple(p for p in a.prep.split(",") if p)
    repo, gs, vocab = load_generator(a.script)
    vocab_chars = set(vocab.label_to_char.values()) | {" "}

    recs = gs.load_natural_corpus(a.script, "test")
    a.model_set = a.model_set or default_set()
    field = "unicode_continuous" if a.script == "jawa" else "unicode_raw"
    sents = []
    for r in recs:
        t = r.get(field) or r.get("unicode") or ""
        t = "".join(c for c in t if c in vocab_chars)
        t = " ".join(t.split())
        if len(ev.clean(t)) >= 8:
            sents.append(gs.vary_spelling(a.script, t) if a.varied else t)
    fonts_all = [p for p in gs.FONTS_MAP[a.script] if p.exists()]
    fontsets = {name: [p for p in gs.font_split(fonts_all, split) if a.fonts in p.name]
                for name, split in (("train", "train"), ("unseen", "val"))}
    out_dir = OUT_ROOT / "synthetic_stress" / (a.script + (f"_{a.tag}" if a.tag else ""))
    (out_dir / "examples").mkdir(parents=True, exist_ok=True)

    rows = []
    for fs_name, fonts in fontsets.items():
        for font in fonts[shard_i::shard_n]:
            for layout in ("short", "line", "para"):
                for cond in ("clean", "photo", "edge", "screen"):
                    for _k in range(a.per_font):
                        for _attempt in range(30):
                            if layout == "short":
                                s = rng.choice(sents)
                                text = gs.crop_continuous_jawa(s.replace(" ", ""), 4, 12) if a.script == "jawa" \
                                    else " ".join(s.split()[: rng.randint(1, 2)])
                                lines = [text]
                            elif layout == "line":
                                lines = [rng.choice(sents)]
                            else:
                                para = ("" if a.script == "jawa" else " ").join(rng.sample(sents, rng.randint(3, 5)))
                                lines = wrap(a.script, para, gs, font, MAX_LINE_PX)[:6]
                            if gs.fonts_covering("".join(lines), [font]):
                                break
                        else:
                            continue
                        img = degrade(render(lines, font), cond, rng)
                        if a.dump:
                            a.dump.mkdir(parents=True, exist_ok=True)
                            stem = f"{a.script}_{shard_i}_{len(rows):04d}"
                            cv2.imwrite(str(a.dump / f"{stem}.png"), img)
                            (a.dump / f"{stem}.json").write_text(json.dumps(
                                {"gt": gt_of(a.script, lines)[0], "cond": cond, "layout": layout, "fontset": fs_name}))
                            rows.append({})
                            continue
                        res = lens.ocr_image(img, "auto" if a.script_auto else a.script, a.model_set, a.mode, prep)
                        gt, gt_sp = gt_of(a.script, lines)
                        pred = ev.clean(res["text"])
                        pred_sp = " ".join(res["text"].split())
                        row = {"font": font.name, "fontset": fs_name, "layout": layout, "cond": cond,
                               "n_lines_gt": len(lines), "n_lines_pred": sum(1 for l in res["lines"] if l["text"]),
                               "gt": gt, "app": {"pred": pred}, "ed": ev.levenshtein(gt, pred),
                               "edge_ins": edge_insertions(gt, pred)}
                        if a.script == "sunda":
                            row["ed_spaced"] = ev.levenshtein(gt_sp, pred_sp)
                            row["len_spaced"] = len(gt_sp)
                        rows.append(row)
                        if row["ed"] and len([r for r in rows if r["ed"]]) <= 40:
                            cv2.imwrite(str(out_dir / "examples" / f"{len(rows):04d}_{layout}_{cond}_{font.stem[:20]}.png"), img)
            print(f"{fs_name:6s} {font.name:40s} rows={len(rows)}", flush=True)

    if a.dump:
        return
    with (out_dir / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def summ(rs):
        tot = sum(len(r["gt"]) for r in rs) or 1
        return {"n": len(rs), "acc": round(100 - 100 * sum(r["ed"] for r in rs) / tot, 2),
                "exact": round(100 * sum(r["ed"] == 0 for r in rs) / max(1, len(rs)), 1),
                "edge_ins": round(sum(r["edge_ins"] for r in rs) / max(1, len(rs)), 2),
                "lines_ok": round(100 * sum(r["n_lines_pred"] == r["n_lines_gt"] for r in rs) / max(1, len(rs)), 1)}

    md = [f"# Synthetic stress test — {a.script}", "",
          f"Model set `{a.model_set}`, mode `{a.mode}`, prep `{','.join(prep) or '-'}`. Text: corpus_v2 **test** split (never trained on). "
          "`unseen` fonts = the 20% held out from training by `font_split`.", "",
          "acc = karakter benar (spasi diabaikan), exact = gambar 100% benar, "
          "edge_ins = rata-rata karakter tambahan di awal/akhir, lines_ok = jumlah baris terdeteksi benar.", "",
          "| fonts | layout | cond | n | acc | exact | edge_ins | lines_ok |", "|---|---|---|---:|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["fontset"], r["layout"], r["cond"])].append(r)
    for (fsn, lay, cond), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] != "train", ["short", "line", "para"].index(kv[0][1]), kv[0][2])):
        s = summ(rs)
        md.append(f"| {fsn} | {lay} | {cond} | {s['n']} | {s['acc']}% | {s['exact']}% | {s['edge_ins']} | {s['lines_ok']}% |")
    tot = summ(rows)
    md += ["", f"**Total**: {tot['n']} gambar, acc {tot['acc']}%, exact {tot['exact']}%.", ""]
    if a.script == "sunda":
        sp = 100 - 100 * sum(r["ed_spaced"] for r in rows) / max(1, sum(r["len_spaced"] for r in rows))
        md += [f"Dengan spasi dihitung (Sunda): acc {sp:.2f}%.", ""]
    md += ["## Per font (semua kondisi, terburuk dulu)", "", "| font | set | n | acc | exact |", "|---|---|---:|---:|---:|"]
    by_font = defaultdict(list)
    for r in rows:
        by_font[(r["font"], r["fontset"])].append(r)
    for (fn, fsn), rs in sorted(by_font.items(), key=lambda kv: summ(kv[1])["acc"]):
        s = summ(rs)
        md.append(f"| {fn} | {fsn} | {s['n']} | {s['acc']}% | {s['exact']}% |")
    md += ["", "## Karakter terlemah (recall di posisi yang benar, n>=20)", "",
           "| char | name | n | recall | misplaced | top confusions |", "|---|---|---:|---:|---:|---|"]
    rep = ev.char_report(rows, "app")
    for c, v in sorted(rep.items(), key=lambda kv: kv[1]["recall_pct"]):
        if v["total"] >= 20:
            conf = " ".join(f"{x}({n})" for x, n in v["top_confusions"])
            md.append(f"| {c} | {unicodedata.name(c, '?')} | {v['total']} | {v['recall_pct']}% | {v['misplaced']} | {conf} |")
            if len(md) > 400:
                break
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:40]))


if __name__ == "__main__":
    main()
