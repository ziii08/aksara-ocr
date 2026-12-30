"""NusaAksara with the Flutter test app's old pipeline (legacy baseline, scores since V2.1).

    python eval/nusaaksara_eval.py --models-dir models/v2.5 [--limit N]

Modes:
  app    : the app's segmentation (lines, then chunks at gaps) -> Otsu preprocess -> greedy CTC
  direct : whole image squeezed into one 64x512 input, no segmentation
The Lens pipeline that users get is scored by eval/lens_eval.py (use that for new decisions).

Metric: CER over Unicode code points, whitespace and format chars (ZWNJ etc.) removed, NFC.
  cer_full   : vs the full ground truth
  cer_vocab  : vs ground truth filtered to characters the model can emit
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aksara_ocr.metrics import char_report, clean, levenshtein  # noqa: E402
from aksara_ocr.orthography import spell  # noqa: E402
from aksara_ocr.recognizer import OCR  # noqa: E402
from eval.common import DATA, OUT_ROOT  # noqa: E402

OUT = OUT_ROOT / "nusaaksara_eval"


def summarize(rows: list[dict], key: str) -> dict:
    if not rows:
        return {}
    gt_len = sum(len(r["gt"]) for r in rows)
    gtv_len = sum(len(r["gt_vocab"]) for r in rows)
    return {
        "samples": len(rows),
        "exact_pct": round(100 * sum(r[key]["pred"] == r["gt"] for r in rows) / len(rows), 2),
        "cer_full_pct": round(100 * sum(r[key]["ed_full"] for r in rows) / max(gt_len, 1), 2),
        "cer_vocab_pct": round(100 * sum(r[key]["ed_vocab"] for r in rows) / max(gtv_len, 1), 2),
        "char_acc_full_pct": round(100 - 100 * sum(r[key]["ed_full"] for r in rows) / max(gt_len, 1), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--models-dir", type=Path, required=True,
                    help="model set folder with aksara_<script>_ocr.tflite + labels_<script>.json")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--scripts", default="jawa,sunda")
    args = ap.parse_args()
    out_dir = args.out
    scripts = tuple(args.scripts.split(","))

    manifest = [json.loads(l) for l in (DATA / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    models = {s: OCR(s, args.models_dir) for s in scripts}
    rows, missing, label_errors = [], 0, []
    per_script_n = Counter()

    for m in manifest:
        s = m["script"]
        if s not in models:
            continue
        if args.limit and per_script_n[s] >= args.limit:
            continue
        path = DATA / m["file"]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
        if img is None:
            missing += 1
            continue
        per_script_n[s] += 1
        ocr = models[s]
        gt = spell(s, clean(m["transcription"]))
        latin = sum(c.isascii() and c.isalpha() for c in gt)
        if latin > 0.3 * max(1, len(gt)):
            # Dataset label error: transcription given in Latin, not in script (e.g. Jawa_63).
            label_errors.append(m["file"])
            continue
        gt_vocab = "".join(c for c in gt if c in ocr.vocab)
        row = {"file": m["file"], "script": s, "w": int(img.shape[1]), "h": int(img.shape[0]),
               "gt": gt, "gt_vocab": gt_vocab, "oov_chars": sorted(set(gt) - ocr.vocab)}
        for mode in ("app", "direct"):
            pred, n_lines, n_chunks = ocr.run(img, mode)
            pred = clean(pred)
            row[mode] = {"pred": pred, "lines": n_lines, "chunks": n_chunks,
                         "ed_full": levenshtein(gt, pred), "ed_vocab": levenshtein(gt_vocab, pred)}
        rows.append(row)

    summary = {"missing_images": missing, "excluded_latin_gt": label_errors, "scripts": {}}
    for s in scripts:
        sr = [r for r in rows if r["script"] == s]
        if not sr:
            continue
        oov = Counter(c for r in sr for c in r["oov_chars"])
        summary["scripts"][s] = {
            "app": summarize(sr, "app"),
            "direct": summarize(sr, "direct"),
            "rows_with_oov_chars": sum(1 for r in sr if r["oov_chars"]),
            "top_oov_chars": [(c, f"U+{ord(c):04X}", unicodedata.name(c, "?"), n) for c, n in oov.most_common(10)],
            "median_gt_len": int(np.median([len(r["gt"]) for r in sr])),
            "median_aspect_w_over_h": round(float(np.median([r["w"] / r["h"] for r in sr])), 1),
        }
        # breakdown by line length (gt chars) for app mode
        buckets = {"<=15": [], "16-40": [], ">40": []}
        for r in sr:
            n = len(r["gt"])
            buckets["<=15" if n <= 15 else "16-40" if n <= 40 else ">40"].append(r)
        summary["scripts"][s]["app_by_gt_len"] = {k: summarize(v, "app") for k, v in buckets.items() if v}
        summary["scripts"][s]["chars"] = char_report(sr, "app")
        # breakdown by source document: file names are <Script>_<doc>_<line>.png
        by_doc: dict[str, list] = {}
        for r in sr:
            parts = Path(r["file"]).stem.split("_")
            by_doc.setdefault("_".join(parts[:-1]), []).append(r)
        summary["scripts"][s]["app_by_source_doc"] = {
            k: summarize(v, "app") for k, v in sorted(by_doc.items(), key=lambda kv: int(kv[0].split("_")[-1]) if kv[0].split("_")[-1].isdigit() else 0)
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    md = ["# NusaAksara real-image eval", "", f"Models: `{args.models_dir}`", "",
          "Locked test set — evaluation only (NusaAksara is non-commercial). CER over Unicode codepoints,",
          "whitespace removed. Rows whose ground truth is Latin text (dataset label errors) are excluded:",
          f"{len(label_errors)} rows.", ""]
    for s, d in summary["scripts"].items():
        md += [f"## {s} ({d['app']['samples']} images, median {d['median_gt_len']} chars, aspect {d['median_aspect_w_over_h']})", "",
               "| mode | exact | char acc | CER full | CER in-vocab |", "|---|---:|---:|---:|---:|"]
        for mode in ("app", "direct"):
            x = d[mode]
            md.append(f"| {mode} | {x['exact_pct']}% | {x['char_acc_full_pct']}% | {x['cer_full_pct']}% | {x['cer_vocab_pct']}% |")
        md += ["", "By GT length (app mode):", "", "| len | n | exact | CER |", "|---|---:|---:|---:|"]
        for k, x in d["app_by_gt_len"].items():
            md.append(f"| {k} | {x['samples']} | {x['exact_pct']}% | {x['cer_full_pct']}% |")
        md += ["", "By source document (app mode, worst first):", "", "| doc | n | exact | CER |", "|---|---:|---:|---:|"]
        for k, x in sorted(d["app_by_source_doc"].items(), key=lambda kv: -kv[1]["cer_full_pct"]):
            md.append(f"| {k} | {x['samples']} | {x['exact_pct']}% | {x['cer_full_pct']}% |")
        md += ["", "Per-character recall at the right position (app mode, n>=15, worst first).",
               "`misplaced` = read but at a shifted position (ordering error).", "",
               "| char | name | n | recall | misplaced | top confusions |", "|---|---|---:|---:|---:|---|"]
        worst = sorted((v["recall_pct"], c, v) for c, v in d["chars"].items() if v["total"] >= 15)
        for rec, c, v in worst[:25]:
            conf = " ".join(f"{x}({k})" for x, k in v["top_confusions"])
            md.append(f"| {c} | {v['name'].replace('JAVANESE ', '').replace('SUNDANESE ', '')} | {v['total']} | {rec}% | {v['misplaced']} | {conf} |")
        md += ["", f"Rows with characters the model cannot emit: {d['rows_with_oov_chars']}", ""]
        for _c, cp, name, n in d["top_oov_chars"]:
            md.append(f"- {cp} {name}: {n}")
        md.append("")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
