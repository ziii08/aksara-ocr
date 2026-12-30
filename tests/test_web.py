"""The browser version (web/): the page it builds, its texts, and the repeated runs that stand in for waiting on a model."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from aksara_ocr.scripts import SCRIPTS

ROOT = Path(__file__).resolve().parents[1]

# in its own process: engine.py replaces the ai_edge_litert module
REPLAY = r"""
import base64, json, sys
sys.path[:0] = [".", "lens", "web"]
import cv2, numpy as np
from ai_edge_litert.interpreter import Interpreter
import engine
from aksara_ocr import pipeline
from aksara_ocr.models import default_set, model_sets
folder = model_sets()[default_set()]["path"]
real = {}
for s in ("jawa", "sunda"):
    real[s] = Interpreter(model_path=str(folder / f"aksara_{s}_ocr.tflite")); real[s].allocate_tensors()
class Js:
    def __init__(self, a): self.a = a
    def to_py(self): return self.a
def run(s, x):
    it = real[s]; it.set_tensor(it.get_input_details()[0]["index"], x.reshape(1, 64, 512, 1)); it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"]).copy()
img = np.full((200, 700), 255, np.uint8)
for y in (30, 120):
    for x in range(40, 640, 45):
        cv2.rectangle(img, (x, y), (x + 22, y + 40), 0, 5)
data = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1]).decode()
engine.start(json.dumps({"image": data, "only_aksara": False}))
for runs in range(1, 13):
    answer = engine.step()
    if answer: break
    for i, (s, x) in enumerate(engine.wanted()): engine.give(i, Js(run(s, x)))
class Direct(engine.Interpreter):
    def invoke(self): self.y = run(self.script, self.x)
engine.Interpreter.invoke = Direct.invoke
want = pipeline.ocr_image(img, only_aksara=False)
print(json.dumps([runs, json.loads(answer)["text"], want["text"]]))
"""


def test_page_has_its_hooks():
    sys.path.insert(0, str(ROOT / "web"))
    import build
    html = build.page()
    assert html.index("engine.js") < html.index("loadModels()")  # /api/ is answered before the page asks
    assert html.count('id="loading"') == 1
    assert 'id="langBtn"' in html and "languagechange" in html
    assert "languagechange" in (ROOT / "web" / "engine.js").read_text(encoding="utf-8")  # the loading line follows the button
    for el in ("modelSet", "compareSet", "mode", "prep", "debugBtn"):
        assert f'id="{el}"' in html and f"#{el}" in build.HIDE


def test_sending_needs_a_receiver():
    sys.path.insert(0, str(ROOT / "web"))
    import build
    without, given = build.page(), build.page("https://r.example")
    assert 'src="send.js"' not in without and ".saverow { display: none" in without
    assert 'src="send.js"' in given and '"https://r.example"' in given and ".saverow { display: none" not in given


def test_examples_are_there():
    sys.path.insert(0, str(ROOT / "web"))
    import build
    names = re.findall(r'data-example="(\w+)"', build.page())
    assert set(names) == {"jawa", "sunda"}
    for name in names:
        assert (ROOT / "lens" / "examples" / f"{name}.jpg").stat().st_size < 150_000  # downloaded on a phone


def test_every_text_is_in_the_table_in_both_languages():
    sys.path.insert(0, str(ROOT / "web"))
    import build
    html = build.page()
    start = html.index("const TEXTS = ") + len("const TEXTS = ")
    end = html.index("\n};\n", start) + 2
    table = json.loads(html[start:end])
    code = html[:start] + html[end:] + "".join(
        (ROOT / "web" / n).read_text(encoding="utf-8") for n in ("engine.js", "worker.js", "send.js"))
    code = code.replace("Aksara Lens", "")  # the name of the page, the same in both languages
    assert set(SCRIPTS) <= set(table), "a script without a name in Lens"
    for key, t in table.items():
        assert set(t) == {"id", "en"} and t["id"] and t["en"], key
        assert sorted(re.findall(r"\{\w+\}", t["id"])) == sorted(re.findall(r"\{\w+\}", t["en"])), key
        assert f'"{key}"' in code or key in SCRIPTS, f"{key} is not used"
        if t["id"] != t["en"]:  # the whole Indonesian text as a string or an element's text
            text = r"[^\n]*?".join(map(re.escape, re.split(r"\{\w+\}", t["id"])))
            assert not re.search(rf"[>\"'`]{text}[<\"'`]", code), f"{t['id']!r} is written outside the table"
    used = re.findall(r'data-t(?:-title)?="(\w+)"|\btr\("(\w+)"|\bsay\("(\w+)"|\b(?:stage|text): "(\w+)"', code)
    assert len(used) > 60
    for key in {k for m in used for k in m if k}:
        assert key in table, key


def test_repeated_runs_end_with_the_direct_reading():
    from aksara_ocr.models import model_sets
    if not any(len(s["scripts"]) == 2 for s in model_sets().values()):
        pytest.skip("no model set installed")
    out = subprocess.run([sys.executable, "-c", REPLAY], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    runs, got, want = json.loads(out.stdout.strip().splitlines()[-1])
    assert runs > 1 and got == want and want
