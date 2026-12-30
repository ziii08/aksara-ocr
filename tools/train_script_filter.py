#!/usr/bin/env python3
"""Train script_filter.json for one model set: aksara lines (scanned Jawa lines from Wikisource, rendered lines
of every script) against Latin lines rendered the same way (photo-like, cleaned like inference).
NusaAksara is NOT used here; it is the check afterwards (how many real aksara lines get dropped).

    python tools/train_script_filter.py --model-set v2.5     # writes models/v2.5/script_filter.json
"""
import argparse
import gzip
import json
import multiprocessing
import random
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aksara_ocr import pipeline as lens  # noqa: E402
from aksara_ocr import script_filter as sf  # noqa: E402
from aksara_ocr.models import default_set, model_sets  # noqa: E402
from aksara_ocr.scripts import SCRIPTS  # noqa: E402
from training import generate_sequence as gs  # noqa: E402
from training import realistic  # noqa: E402

LATIN_FONTS = [p for p in map(Path, [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Italic.ttf", "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf", "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf", "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf", str(Path.home() / ".fonts/Roboto-Medium.ttf"),
]) if p.exists()]
EXTRA = ["Home Berita Sepakbola Budaya Wisata", "Kamis, 15 Sep 2022 10:30 WIB", "Rp65.000*/bulan", "12/22/2026 06:25",
         "Contoh aksara Sunda. (Foto: Istimewa)", "Bandung - Saat melintasi berbagai jalan", "detikJabar", "Hide Ads",
         "Mengenal Aksara Sunda: Swara, Ngagena hingga Rarangken", "SAMSUNG", "Master corporate travel easily", "0", "TAKE",
         "BAB I", "Halaman 12", "www.example.com", "ISBN 978-602-1234-56-7", "Jl. Asia Afrika No. 8", "© 2026"]


def latin_texts(rnd):
    out = list(EXTRA)
    for path in sorted(ROOT.glob("data/*/corpus_v2/train.jsonl")):  # NusaX sentences carry their Latin original
        for line in open(path, encoding="utf-8"):
            w = json.loads(line)["latin"].split()
            for _ in range(2):
                n = rnd.choice([1, 2, 3, 4, 6, 8, 10])
                a = rnd.randint(0, max(0, len(w) - n))
                t = " ".join(w[a: a + n])
                out.append(t.upper() if rnd.random() < 0.12 else t.title() if rnd.random() < 0.2 else t)
    return out


def sample_features(ocr, script, canvas):
    probs = ocr.probs(canvas)
    ids = probs.argmax(axis=1)
    labels = [ocr.labels[i] for t, i in enumerate(ids) if i != ocr.blank and i < len(ocr.labels) and (t == 0 or i != ids[t - 1])]
    return sf.features(script, canvas, probs, ocr.blank, labels)


def fit(X, Y, steps: int = 4000):
    """Logistic regression with L2 on standardised features."""
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        w -= 0.1 * (Z.T @ (p - Y) / len(Y) + 1e-3 * w)
        b -= 0.1 * float((p - Y).mean())
    return mu, sd, w, b


def predict(X, mu, sd, w, b):
    return 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b)))


def samples(model_set: str, script: str, n: int, seed: int):
    """Features of n Latin and n aksara lines, and which is which."""
    rnd = random.Random(seed)
    random.seed(seed)
    np.random.seed(seed)
    lat = latin_texts(rnd)
    ocr = lens.get_model(model_set, script)
    fonts = sorted((ROOT / f"data/fonts/{script}").glob("*.[ot]tf"))
    text = [json.loads(l)["text"] for l in gzip.open(ROOT / f"data/{script}/corpus_v2/wikisource.jsonl.gz", "rt")]
    X, Y = [], []

    def add(canvas, y):
        f = sample_features(ocr, script, canvas)
        if f is not None:
            X.append(f)
            Y.append(y)
    for _ in range(n):  # Latin
        t = rnd.choice(lat)
        add(realistic.render(t, str(rnd.choice(LATIN_FONTS)), [rnd.choice(lat)], old_print=0.15, clean=rnd.random() < 0.3), 0)
    for _ in range(n // 2 if script == "jawa" else n):  # rendered aksara
        t = rnd.choice(text)
        t = " ".join(t.split()[: rnd.randint(1, 9)]) if SCRIPTS[script].word_spaces else t[: rnd.randint(4, 50)]
        drawn_by = gs.fonts_covering(t, fonts)  # the others draw boxes, which are not aksara
        if not drawn_by:
            continue
        f = rnd.choice(drawn_by)
        try:
            add(realistic.render(t, str(f), [rnd.choice(text)[:60]], clean=rnd.random() < 0.3), 1)
        except Exception:
            pass
    if script == "jawa":  # scanned lines (training books only)
        d = ROOT / "data/jawa/real_lines"
        rows = rnd.sample([json.loads(l) for l in open(d / "train.jsonl", encoding="utf-8")], n // 2)
        with tarfile.open(d / "images.tar") as tar:
            for r in rows:
                g = cv2.imdecode(np.frombuffer(tar.extractfile(r["file"]).read(), np.uint8), cv2.IMREAD_GRAYSCALE)
                add(realistic.augment_real(g, first=rnd.random() < 0.5), 1)
    return np.stack(X), np.array(Y, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-set", default=None, help="default: the default model set")
    ap.add_argument("--n", type=int, default=1400)
    ap.add_argument("--keep", default="jawa=0.999,sunda=0.99,bali=0.99",
                    help="share of aksara lines to keep, per script (threshold from out-of-fold predictions)")
    ap.add_argument("--jobs", type=int, default=3, help="processes that render and read lines, 0.25 GB each")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", type=Path, help="default: script_filter.json in the model set folder")
    a = ap.parse_args()
    a.model_set = a.model_set or default_set()
    keep = {k: float(v) for k, v in (x.split("=") for x in a.keep.split(","))}
    np.random.seed(5)
    out = {}
    for script in model_sets()[a.model_set]["scripts"]:
        share = [a.n // a.jobs + (i < a.n % a.jobs) for i in range(a.jobs)]
        with ProcessPoolExecutor(a.jobs, multiprocessing.get_context("spawn")) as pool:
            parts = list(pool.map(samples, *zip(*((a.model_set, script, n, 5 + i) for i, n in enumerate(share)))))
        X, Y = (np.concatenate(p) for p in zip(*parts))
        # threshold from out-of-fold predictions (no line scores itself), weights from all lines:
        # a single 20% split put the Sunda threshold on two outlier lines of hard fonts (V2.5)
        folds = np.random.permutation(len(Y)) % a.folds
        oof = np.zeros(len(Y))
        for k in range(a.folds):
            tr, va = folds != k, folds == k
            mu, sd, w, b = fit(X[tr], Y[tr])
            oof[va] = predict(X[va], mu, sd, w, b)
        pos = np.sort(oof[Y == 1])
        thr = float(pos[int((1 - keep[script]) * len(pos))])
        latin_dropped = float((oof[Y == 0] < thr).mean())
        mu, sd, w, b = fit(X, Y)
        print(f"{script}: {len(Y)} lines, {a.folds}-fold: aksara kept {(oof[Y == 1] >= thr).mean():.3f}, "
              f"Latin dropped {latin_dropped:.3f}, threshold {thr:.3f}")
        print("   weights:", {n: round(float(v), 2) for n, v in zip(sf.NAMES, w)})
        out[script] = {"mean": mu.tolist(), "std": sd.tolist(), "w": w.tolist(), "b": b, "threshold": thr,
                       "model_set": a.model_set, "keep": keep[script], "latin_dropped": round(latin_dropped, 3)}
    path = a.out or model_sets()[a.model_set]["path"] / "script_filter.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
