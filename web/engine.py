"""Runs the Lens request handler inside the browser (Pyodide), with the models run by LiteRT.js.

The pipeline asks for one line reading at a time and waits for it, but LiteRT.js answers only
asynchronously. So the request is run repeatedly: a reading that is not known yet is noted and answered
with "nothing here"; JavaScript then computes all noted ones and the request runs again, until nothing is
missing. The last run saw only real readings, so its result is the one the desktop version gives."""
from __future__ import annotations

import hashlib
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

HEIGHT, WIDTH, STEPS = 64, 512, 128
known: dict[tuple[str, str], np.ndarray] = {}
missing: dict[tuple[str, str], np.ndarray] = {}
asked = 0  # how often a reading was not known yet


class Interpreter:
    """The part of ai_edge_litert's Interpreter that aksara_ocr uses."""

    def __init__(self, model_path: str):
        path = Path(model_path)
        self.script = path.name.split("_")[1]
        labels = json.loads((path.parent / f"labels_{self.script}.json").read_text(encoding="utf-8"))
        self.nothing = np.zeros((1, STEPS, len(labels["class_names"]) + 1), np.float32)
        self.nothing[..., -1] = 1.0  # the CTC blank

    def allocate_tensors(self) -> None:
        pass

    def get_input_details(self) -> list[dict]:
        return [{"index": 0, "shape": np.array([1, HEIGHT, WIDTH, 1])}]

    def get_output_details(self) -> list[dict]:
        return [{"index": 1, "shape": np.array(self.nothing.shape)}]

    def set_tensor(self, index: int, x: np.ndarray) -> None:
        self.x = x

    def invoke(self) -> None:
        key = (self.script, hashlib.sha1(self.x.tobytes()).hexdigest())
        self.y = known.get(key)
        if self.y is None:
            global asked
            asked += 1
            missing[key] = self.x
            self.y = self.nothing

    def get_tensor(self, index: int) -> np.ndarray:
        return self.y


_litert = types.ModuleType("ai_edge_litert.interpreter")
_litert.Interpreter = Interpreter
sys.modules["ai_edge_litert"] = types.ModuleType("ai_edge_litert")
sys.modules["ai_edge_litert.interpreter"] = _litert
# lens/server.py also is the desktop server; what it needs for that takes a phone over a second to import
_http = types.ModuleType("http.server")
_http.BaseHTTPRequestHandler = _http.ThreadingHTTPServer = object
sys.modules["http.server"] = _http
import server  # noqa: E402  (lens/server.py)

from aksara_ocr import measure, pipeline, recognizer  # noqa: E402

recognizer.WORKERS = 1  # a browser has no threads for Python; engine.js reads the noted lines side by side

steady: dict[tuple, tuple] = {}  # what does not depend on readings: done in the first run only


def once(f):
    """An image is known by its place in memory, which holds as long as everything that makes one is in the
    list below: the next run then gets the very same image. (Hashing a 12 MP photo took 0.2 s on a phone.)"""
    def g(*args):
        key = (f.__name__, *(measure.place(a) if isinstance(a, np.ndarray) else a for a in args))
        if key not in steady:
            steady[key] = (f(*args), args)  # keeping the images keeps their memory from being used again
        return steady[key][0]
    return g


for name in ("decode_image", "shrink", "find_page", "lay_flat", "text_outside", "clean_page", "_ink_points",
             "text_direction", "turn_to_text", "text_plane", "lay_text_flat"):
    setattr(pipeline, name, once(getattr(pipeline, name)))


class NotYet(Exception):
    """Readings are missing."""


def finished(f):
    """What is tried next depends on what was read (is the page upside down?), so wait for the real readings first."""
    def g(*args):
        result = f(*args)
        if missing:
            raise NotYet
        return result
    return g


pipeline.read_page = finished(pipeline.read_page)
pipeline.read_lines = finished(pipeline.read_lines)


def line_once(f):
    """A line whose readings are all known is not decoded again in the next run: on a phone that is most of the time."""
    def g(ocr, crop, want_debug, read=None):
        key = (ocr.it.script, want_debug, crop.shape, hashlib.sha1(crop.tobytes()).hexdigest())
        if key not in steady:
            before = asked
            result = f(ocr, crop, want_debug, read)
            if asked > before:
                return result
            steady[key] = result, None
        return dict(steady[key][0])  # the pipeline adds and removes keys
    return g


pipeline.recognize = line_once(pipeline.recognize)


def start(request: str) -> None:
    global _request, _began
    _began = time.time()
    _request = json.loads(request)
    known.clear()
    steady.clear()
    measure.start_over()


def step() -> str | None:
    """One run: the answer as JSON, or None while readings are missing (see wanted / give)."""
    missing.clear()
    try:
        answer = server.handle_ocr(_request)
    except Exception:
        if not missing:
            raise
        answer = None
    if missing:
        return None
    answer["ms"] = int((time.time() - _began) * 1000)
    return json.dumps(answer, ensure_ascii=False)


def wanted() -> list[tuple[str, np.ndarray]]:
    return [(script, x.reshape(-1)) for (script, _), x in missing.items()]


def give(i: int, y) -> None:
    """The model output for wanted()[i]."""
    known[list(missing)[i]] = np.asarray(y.to_py(), np.float32).reshape(1, STEPS, -1)


def models() -> str:
    return json.dumps({"sets": server.available_sets()})
