import base64
import importlib.util
import json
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
