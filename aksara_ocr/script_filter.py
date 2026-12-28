"""Is a recognised line really aksara? Pages and screens carry Latin text (menus, dates,
captions) that the aksara model "reads" anyway. A small logistic model on what the recognizer
saw decides per line; trained by tools/train_script_filter.py for one model set.

The weights depend on the recognizer they were trained with: a model set folder can carry its
own script_filter.json (V2.8 and V2.9 do); otherwise the packaged one, trained for V2.5, is used."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).with_name("script_filter.json")
_cache: dict[Path, dict | None] = {}

# labels that a misread Latin line produces far more often than real text
ODD = {
    "jawa": lambda l: l.startswith(("angka_", "pada_", "rerenggan", "piseleh")) or l.endswith("_murda") or "mahaprana" in l,
    "sunda": lambda l: l.startswith(("digit_", "punct"))
    or l in {"nga_qa", "nga_za", "nga_fa", "nga_va", "nga_xa", "nga_kha", "nga_sya", "avagraha", "space"},
}
NAMES = ["conf", "conf_min", "low60", "low90", "margin", "entropy", "per100", "odd", "comps", "comp_w", "top", "bottom", "fill"]


def features(script: str, canvas: np.ndarray, probs: np.ndarray, blank: int, labels: list[str]) -> np.ndarray | None:
    """canvas: the 64x512 model input (white ink on black); probs: [T, classes] softmax."""
    ids = probs.argmax(axis=1)
    keep = [t for t in range(len(ids)) if ids[t] != blank and (t == 0 or ids[t] != ids[t - 1])]
    cols = np.where((canvas > 100).any(axis=0))[0]
    rows = np.where((canvas > 100).any(axis=1))[0]
    if not keep or cols.size == 0:
        return None
    p = probs[keep]
    top = np.sort(p, axis=1)
    conf = top[:, -1]
    ink = canvas > 100
    width, height = cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1
    n, _, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    big = st[1:][st[1:, cv2.CC_STAT_AREA] >= 6]
    band = ink[rows[0]: rows[-1] + 1].sum(axis=1).astype(np.float32)
    q = max(1, len(band) // 4)
    stride = canvas.shape[1] // probs.shape[0]  # input pixels per model step (4 at 512 px / 128 steps)
    ent = -(probs * np.log(probs + 1e-9)).sum(axis=1)[cols[0] // stride: cols[-1] // stride + 1].mean()
    odd = ODD[script]
    return np.array([
        conf.mean(), conf.min(), (conf < 0.6).mean(), (conf < 0.9).mean(), (top[:, -1] - top[:, -2]).mean(), ent,
        100 * len(keep) / width,                          # letters per 100 px of ink
        sum(odd(l) for l in labels) / max(1, len(labels)),  # digits, punctuation, loan letters
        100 * len(big) / width,                            # pieces of ink per 100 px
        float(np.median(big[:, cv2.CC_STAT_WIDTH])) / height if len(big) else 0.0,
        band[:q].sum() / band.sum(), band[-q:].sum() / band.sum(),  # ink above / below the middle
        ink[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1].mean(),
    ], dtype=np.float32)


def load(model_dir: Path | None = None) -> dict | None:
    path = model_dir / "script_filter.json" if model_dir and (model_dir / "script_filter.json").exists() else WEIGHTS
    if path not in _cache:
        _cache[path] = json.loads(path.read_text()) if path.exists() else None
    return _cache[path]


def aksara_probability(script: str, feats: list[np.ndarray], weights: list[float],
                       model_dir: Path | None = None) -> float | None:
    m = load(model_dir)
    if m is None or script not in m or not feats:
        return None
    x = np.average(np.stack(feats), axis=0, weights=np.maximum(weights, 1e-3))
    s = m[script]
    z = (x - np.array(s["mean"])) / np.array(s["std"])
    return float(1 / (1 + np.exp(-(z @ np.array(s["w"]) + s["b"]))))


def threshold(script: str, model_dir: Path | None = None) -> float:
    m = load(model_dir)
    return m[script]["threshold"] if m and script in m else 0.0
