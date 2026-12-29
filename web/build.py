#!/usr/bin/env python3
"""Build the browser version of Aksara Lens: static files, no server (see web/README.md).

    python web/build.py                       # -> web/dist/
    python -m http.server -d web/dist 8790    # try it on http://127.0.0.1:8790
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from aksara_ocr.models import default_set, model_sets  # noqa: E402

REPO = "https://github.com/ziii08/aksara-ocr"
DOWNLOAD_MB = 35  # runtime 22 MB compressed, models 11 MB
# settings that only make sense on the developer's machine
HIDE = (".ctl:has(> :is(#modelSet, #compareSet, #mode, #prep)), #debugBtn, .saverow { display: none !important }")
NOTE = f"""<div class="note"><span id="loading"></span>
  <a href="{REPO}" target="_blank" rel="noopener" data-t="about"></a></div>"""
STYLE = """<style>
  .note { display: flex; flex-wrap: wrap; gap: 4px 14px; padding: 6px 14px; font-size: 12px; color: var(--muted);
    background: var(--panel); border-bottom: 1px solid var(--line); }
  .note a { color: var(--accent); }
  .note .bad { color: var(--bad); }
  .app { grid-template-rows: auto auto 1fr; }
  """ + HIDE + "\n</style>"


def page() -> str:
    html = (ROOT / "lens" / "index.html").read_text(encoding="utf-8")
    for old, new in (("</head>", f"{STYLE}\n<script>window.DOWNLOAD_MB = {DOWNLOAD_MB};</script>\n"
                                 '<script src="engine.js"></script>\n</head>'),
                     ("</header>", "</header>\n  " + NOTE)):
        if html.count(old) != 1:
            raise SystemExit(f"lens/index.html: expected one {old}")
        html = html.replace(old, new)
    return html


def build(out: Path, key: str) -> None:
    shutil.rmtree(out, ignore_errors=True)
    (out / "model").mkdir(parents=True)
    (out / "index.html").write_text(page(), encoding="utf-8")
    for name in ("engine.js", "worker.js", "models.js"):
        shutil.copy(HERE / name, out / name)
    shutil.copytree(ROOT / "lens" / "examples", out / "examples", ignore=shutil.ignore_patterns("*.md"))
    shutil.copy(HERE / "SPACE.md", out / "README.md")
    shutil.copy(ROOT / "LICENSE", out / "LICENSE")
    with zipfile.ZipFile(out / "code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted((ROOT / "aksara_ocr").glob("*")):
            if path.suffix in (".py", ".json"):
                z.write(path, f"aksara_ocr/{path.name}")
        z.write(ROOT / "lens" / "server.py", "server.py")
        z.write(HERE / "engine.py", "engine.py")
    files = [f"{kind.format(s)}" for s in model_sets()[key]["scripts"] for kind in ("aksara_{}_ocr.tflite", "labels_{}.json")]
    folder = model_sets()[key]["path"]
    files += [n for n in ("script_filter.json", "info.json") if (folder / n).exists()]
    for name in files:
        shutil.copy(folder / name, out / "model" / name)
    (out / "manifest.json").write_text(json.dumps({"set": key, "files": files, "code": "code.zip"}) + "\n")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: model set {key}, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE / "dist")
    ap.add_argument("--set", default=None, help="model set (default: the default set of Lens)")
    a = ap.parse_args()
    build(a.out, a.set or default_set())
