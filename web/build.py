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
DOWNLOAD_MB = 40  # runtime 22 MB compressed, models 16 MB
# settings that only make sense on the developer's machine
HIDE = ".ctl:has(> :is(#modelSet, #compareSet, #mode, #prep)), #debugBtn { display: none !important }"
NOTE = f"""<div class="note"><span id="loading"></span>
  <a href="{REPO}" target="_blank" rel="noopener" data-t="about"></a></div>"""
# over the camera on a phone, a line at the bottom on a laptop; beside a photo only while something is loading
STYLE = """<style>
  .note { position: absolute; left: 16px; right: 16px; top: 66px; z-index: 5; text-align: center; font-size: 13px; line-height: 1.45;
    color: #fff; text-shadow: 0 1px 4px #000; pointer-events: none; }
  .note a { color: var(--blue); pointer-events: auto; white-space: nowrap; }
  .note .bad { color: var(--bad); }
  .has-image .note:not(.wait), .has-image .note a { display: none; }
  @media (min-width: 900px) {
    .note, .has-image .note:not(.wait) { position: static; order: 1; display: flex; flex-wrap: wrap; justify-content: space-between;
      gap: 4px 20px; padding: 0 28px 14px; text-align: left; color: var(--muted); text-shadow: none; }
    .has-image .note a { display: inline; }
  }
  dialog.send { width: min(440px, calc(100vw - 32px)); padding: 22px; border: 0; border-radius: 24px;
    background: var(--card); color: var(--soft); }
  dialog.send::backdrop { background: rgba(0,0,0,.6); }
  dialog.send h2 { margin: 0 0 12px; font-size: 19px; font-weight: 600; color: var(--text); }
  dialog.send canvas { display: block; max-width: 100%; max-height: 30vh; border-radius: 12px; }
  dialog.send p { margin: 12px 0 0; }
  dialog.send form { display: flex; justify-content: flex-end; gap: 8px; margin-top: 20px; }
  """ + HIDE + "\n</style>"


def page(receiver: str = "") -> str:
    """receiver: address of the Worker that takes corrections (receiver/); without one nothing can be sent."""
    send = (f'<script>window.RECEIVER = {json.dumps(receiver)};</script>\n<script src="send.js"></script>' if receiver
            else "<style>.saverow { display: none !important }</style>")
    html = (ROOT / "lens" / "index.html").read_text(encoding="utf-8")
    for old, new in (("</head>", f"{STYLE}\n<script>window.DOWNLOAD_MB = {DOWNLOAD_MB};</script>\n"
                                 '<script src="engine.js"></script>\n' + send + "\n</head>"),
                     ("</header>", "</header>\n  " + NOTE)):
        if html.count(old) != 1:
            raise SystemExit(f"lens/index.html: expected one {old}")
        html = html.replace(old, new)
    return html


def build(out: Path, key: str, receiver: str) -> None:
    shutil.rmtree(out, ignore_errors=True)
    (out / "model").mkdir(parents=True)
    (out / "index.html").write_text(page(receiver), encoding="utf-8")
    for name in ("engine.js", "worker.js", "models.js", *(["send.js"] if receiver else [])):
        shutil.copy(HERE / name, out / name)
    shutil.copytree(ROOT / "lens" / "examples", out / "examples", ignore=shutil.ignore_patterns("*.md"))
    shutil.copy(HERE / "SPACE.md", out / "README.md")
    for name in ("LICENSE", "NOTICE"):
        shutil.copy(ROOT / name, out / name)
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
    ap.add_argument("--receiver", default="", help="https address that takes corrections (receiver/); default: nothing can be sent")
    a = ap.parse_args()
    build(a.out, a.set or default_set(), a.receiver.rstrip("/"))
