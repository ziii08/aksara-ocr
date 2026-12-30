"""Model sets: folders holding aksara_<script>_ocr.tflite + labels_<script>.json for one or more
scripts. They are looked up in $AKSARA_MODELS (os.pathsep-separated) or else <repo>/models/ (an
installed package: the user cache, see data_home) and ./models.
An optional info.json in a set folder gives {"label": "...", "default": true, "order": 0}.
A set folder may also carry script_filter.json trained for its models (see script_filter.py)."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from .recognizer import OCR
from .scripts import SCRIPTS

ROOT = Path(__file__).resolve().parents[1]
_models: dict[tuple[str, str], OCR] = {}


def data_home() -> Path:
    """Where downloads go: the repository when run from a checkout, else a folder in the user's cache."""
    if (ROOT / "pyproject.toml").exists():
        return ROOT
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "aksara-ocr"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "aksara-ocr"


def model_dirs() -> list[Path]:
    env = os.environ.get("AKSARA_MODELS")
    if env:
        return [Path(p) for p in env.split(os.pathsep) if p]
    return list(dict.fromkeys([data_home() / "models", Path.cwd() / "models"]))


@lru_cache(maxsize=1)
def model_sets() -> dict[str, dict]:
    """key -> {"label", "path", "scripts", "default", "order"}"""
    found = {}
    for base in model_dirs():
        for path in sorted(p for p in base.glob("*") if p.is_dir()):
            scripts = [s for s in SCRIPTS if (path / f"aksara_{s}_ocr.tflite").exists()
                       and (path / f"labels_{s}.json").exists()]
            if not scripts or path.name in found:
                continue
            info = json.loads((path / "info.json").read_text(encoding="utf-8")) if (path / "info.json").exists() else {}
            found[path.name] = {"label": info.get("label", path.name), "path": path, "scripts": scripts,
                                "default": bool(info.get("default")), "order": info.get("order", 100)}
    return dict(sorted(found.items(), key=lambda kv: (not kv[1]["default"], kv[1]["order"], kv[0])))


def available_sets() -> list[dict]:
    return [{"key": k, "label": v["label"], "scripts": v["scripts"]} for k, v in model_sets().items()]


def available_sets_map() -> dict[str, list[str]]:
    return {k: v["scripts"] for k, v in model_sets().items()}


def default_set() -> str:
    sets = model_sets()
    if not sets:
        raise FileNotFoundError(f"no model sets in {', '.join(map(str, model_dirs()))}: "
                                "run `aksara-ocr --download` (from a checkout: tools/fetch_models.py)")
    return next(iter(sets))


def get_model(set_key: str, script: str) -> OCR:
    k = (set_key, script)
    if k not in _models:
        info = model_sets()[set_key]
        _models[k] = OCR(script, info["path"])
        _models[k].set_key = set_key
    return _models[k]
