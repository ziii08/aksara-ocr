import base64
import importlib.util
import json
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def server(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("lens_server", ROOT / "lens" / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "CORR_DIR", tmp_path)
    return mod


def png_url() -> str:
    ok, buf = cv2.imencode(".png", np.full((20, 40), 255, np.uint8))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def test_pair_lines_needs_one_text_line_per_read_line(server):
    lines = [{"box": [0, 0, 10, 5], "text": "ꦲꦤ"}, {"box": [0, 9, 10, 5], "text": ""}, {"box": [0, 6, 10, 5], "text": "ꦕꦫ"}]
    assert server.pair_lines(lines, "ꦲꦤ\nꦕꦫꦏ\n") == [
        {"box": [0, 0, 10, 5], "read": "ꦲꦤ", "truth": "ꦲꦤ"}, {"box": [0, 6, 10, 5], "read": "ꦕꦫ", "truth": "ꦕꦫꦏ"}]
    assert server.pair_lines(lines, "ꦲꦤꦕꦫꦏ") is None


def test_handle_correction_keeps_image_and_text(server, tmp_path):
    req = {"image": png_url(), "script": "sunda", "read": "ᮃᮊ", "truth": "ᮃᮊ᮪",
           "lines": [{"box": [1, 2, 30, 10], "text": "ᮃᮊ"}]}
    out = server.handle_correction(req)
    assert out["paired"] and out["lines"] == 1 and (tmp_path / out["image"]).exists()
    entry = json.loads((tmp_path / "corrections.jsonl").read_text(encoding="utf-8"))
    assert entry["edited"] and entry["lines"][0]["truth"] == "ᮃᮊ᮪"
    with pytest.raises(ValueError):
        server.handle_correction({**req, "script": "latin"})
    with pytest.raises(ValueError):
        server.handle_correction({**req, "truth": "  "})


def test_page_is_served_with_a_language_asked(server):
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with direct.open(f"http://127.0.0.1:{httpd.server_port}/?lang=en", timeout=10) as r:
            assert r.status == 200 and b"const TEXTS" in r.read()
    finally:
        httpd.shutdown()
