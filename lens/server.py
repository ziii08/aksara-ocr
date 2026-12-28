"""Aksara Lens: a small web app to try the OCR on photos, screenshots and scans.

    python lens/server.py                   # http://127.0.0.1:8765
    python lens/server.py --tailscale       # also on this machine's Tailscale IP (your phone, privately)
    python lens/server.py --host 0.0.0.0    # whole local network (anyone on it can use it)

It runs aksara_ocr.pipeline, the same code the evaluators score. Standard-library HTTP server;
needs only the runtime dependencies (ai-edge-litert, opencv, numpy). Model sets are read from
models/ (see models/README.md). Uploaded images are not stored unless --log is given, or the user
presses "Simpan koreksi" for one image (outputs/lens_corrections/, see tools/export_corrections.py).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from aksara_ocr import pipeline  # noqa: E402
from aksara_ocr.models import available_sets, available_sets_map, default_set  # noqa: E402

LOG_DIR = ROOT / "outputs" / "lens_log"
LOG_ENABLED = False  # --log: keep each tested image + result to study failures (stays on this machine)
# "Simpan koreksi" in the page: the image + the text the user confirmed, line by line (stays on this machine)
CORR_DIR = ROOT / "outputs" / "lens_corrections"
MAX_TRUTH = 20_000
MAX_BODY = 40 * 1024 * 1024


def decode_image(data_url: str) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(data_url.split(",", 1)[-1]), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("gambar tidak bisa dibaca")
    if img.ndim == 3 and img.shape[2] == 4:  # transparent PNG: flatten on white
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # IMREAD_UNCHANGED ignores the EXIF orientation of phone photos, the browser applies it:
    # decode again so the picture (and the crop the user drew on it) is upright
    return cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)


def handle_ocr(req: dict) -> dict:
    t0 = time.time()
    gray = decode_image(req["image"])
    sets = available_sets_map()
    set_key = req.get("model_set") if req.get("model_set") in sets else default_set()
    mode = req.get("mode", pipeline.DEFAULT_MODE)
    prep = tuple(req.get("prep", pipeline.DEFAULT_PREP))
    oa = bool(req.get("only_aksara", True))
    res = pipeline.ocr_image(gray, req.get("script", "auto"), set_key, mode, prep, oa, bool(req.get("debug")),
                             req.get("crop"))
    cmp_key = req.get("compare_set")
    if cmp_key and cmp_key != set_key and res["script"] in sets.get(cmp_key, []):
        cmp = pipeline.ocr_image(gray, res["script"], cmp_key, mode, prep, oa, False, req.get("crop"))
        res["compare"] = {"model_set": cmp_key, "text": cmp["text"], "conf": cmp["conf"]}
    res["ms"] = int((time.time() - t0) * 1000)
    if LOG_ENABLED:
        log_request(req, res)
    return res


def pair_lines(lines: list[dict], truth: str) -> list[dict] | None:
    """Pair the confirmed text with the boxes of the lines that were read: one text line per read
    line, in order. None when the user added or removed lines (the image is still kept)."""
    read = [l for l in lines if l.get("text")]
    rows = truth.strip("\n").split("\n")
    if not read or len(rows) != len(read):
        return None
    return [{"box": [round(v) for v in l["box"]], **({"turn": round(float(l["turn"]), 2)} if l.get("turn") else {}),
             "read": l["text"], "truth": t.strip()} for l, t in zip(read, rows)]


def save_image(data_url: str, folder: Path) -> str:
    """Store an uploaded image once, named by its hash; returns the file name."""
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    head = data_url[:40]
    ext = ".jpg" if "jpeg" in head or "jpg" in head else ".webp" if "webp" in head else ".png"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{hashlib.sha1(raw).hexdigest()[:12]}{ext}"
    if not path.exists():
        path.write_bytes(raw)
    return path.name


def handle_correction(req: dict) -> dict:
    """Keep the image with the text the user confirmed or corrected, for evaluation and training data."""
    script, truth = req.get("script"), req.get("truth", "")
    if script not in ("jawa", "sunda"):
        raise ValueError("aksara harus jawa atau sunda")
    if not isinstance(truth, str) or not truth.strip() or len(truth) > MAX_TRUTH:
        raise ValueError("teks koreksi kosong atau terlalu panjang")
    decode_image(req["image"])  # refuse what is not an image before storing it
    name = save_image(req["image"], CORR_DIR)
    lines = pair_lines(req.get("lines", []), truth)
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "image": name, "script": script,
             "model_set": req.get("model_set"), "crop": req.get("crop"), "read": req.get("read", ""),
             "truth": truth, "edited": truth.strip() != req.get("read", "").strip(), "lines": lines}
    with (CORR_DIR / "corrections.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"image": name, "lines": len(lines) if lines else 0, "paired": lines is not None}


def log_request(req: dict, res: dict) -> None:
    """Keep each distinct image once (by hash) and append every run's settings + output."""
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "image": save_image(req["image"], LOG_DIR),
             "settings": {**{k: req.get(k) for k in ("script", "model_set", "mode", "crop", "compare_set")},
                          "prep": list(req.get("prep", pipeline.DEFAULT_PREP))},
             "script": res["script"], "text": res["text"], "conf": res["conf"], "auto": res.get("auto"),
             "turn": round(res.get("turn", 0.0), 2),
             "compare": res.get("compare"),
             "lines": [{"box": [round(v) for v in l["box"]], "text": l["text"], "conf": l["conf"],
                        "chunks": [{"box": [round(v) for v in c["box"]], "labels": c["labels"],
                                    "low": [(x["label"], x["p"]) for x in c["low"]]} for c in l["chunks"]]}
                       for l in res["lines"]]}
    with (LOG_DIR / "log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):  # noqa: N802
        if self.path.split("?")[0] in ("/", "/index.html"):  # ?lang=en
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/models":
            self._json(200, {"sets": available_sets()})
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):  # noqa: N802
        handler = {"/api/ocr": handle_ocr, "/api/correction": handle_correction}.get(self.path)
        if handler is None:
            return self._send(404, b"not found", "text/plain")
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_BODY:
                return self._json(413, {"error": "gambar terlalu besar (maks 40 MB)"})
            self._json(200, handler(json.loads(self.rfile.read(n))))
        except ValueError as e:  # bad input: say what is wrong
            self._json(400, {"error": str(e)})
        except Exception as e:  # surface pipeline errors in the UI
            traceback.print_exc()
            self._json(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write(f"{self.address_string()} {fmt % args}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1", help="comma-separated addresses to listen on")
    ap.add_argument("--tailscale", action="store_true", help="also listen on this machine's Tailscale IP (private to your tailnet)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--log", action="store_true", help=f"keep tested images and results in {LOG_DIR.relative_to(ROOT)}/")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # so nohup logs show the URLs immediately
    global LOG_ENABLED
    LOG_ENABLED = a.log
    sets = available_sets()
    if not sets:
        sys.exit("no model sets found: run `python tools/fetch_models.py` (see models/README.md)")
    print("model sets:", ", ".join(f"{s['key']}({'/'.join(s['scripts'])})" for s in sets))
    hosts = [h.strip() for h in a.host.split(",") if h.strip()]
    if a.tailscale:
        ts = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True).stdout.split()
        if not ts:
            sys.exit("tailscale: no IPv4 address (is tailscale up?)")
        hosts.append(ts[0])
        try:
            status = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True).stdout
            print(f"Tailscale name -> http://{json.loads(status)['Self']['DNSName'].rstrip('.')}:{a.port}")
        except (ValueError, KeyError):
            pass
    servers = [ThreadingHTTPServer((h, a.port), Handler) for h in hosts]
    for h in hosts:
        print(f"Aksara Lens -> http://{h}:{a.port}")
    if LOG_ENABLED:
        print(f"logging tested images to {LOG_DIR}")
    for srv in servers[1:]:
        Thread(target=srv.serve_forever, daemon=True).start()
    servers[0].serve_forever()


if __name__ == "__main__":
    main()
