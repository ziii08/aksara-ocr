"""The receiver for corrections (receiver/worker.js), run by Node with a store in memory, and the tool that downloads them."""
import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


@pytest.fixture(scope="module")
def ran():
    if not shutil.which("node"):
        pytest.skip("Node is not installed")
    photo = cv2.imencode(".jpg", np.full((40, 60), 200, np.uint8))[1].tobytes()
    r = subprocess.run(["node", "tests/receiver_requests.mjs", base64.b64encode(photo).decode()],
                       cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    return photo, json.loads(r.stdout)


def test_only_a_correction_from_the_page_is_kept(ran):
    _, got = ran
    status = {k: v[0] for k, v in got["out"].items()}
    assert status == {"good": 200, "get": 404, "path": 404, "stranger": 403, "nowhere": 403, "big": 413, "nojson": 400, "noimage": 400,
                      "notjpeg": 400, "latin": 400, "script": 400, "box": 400, "long": 400, "fast": 429, "full": 503}
    assert got["out"]["good"][1] == "https://page.example" and got["out"]["stranger"][1] is None
    assert len(got["kept"]) == 1
    key, _, options = got["kept"][0]
    assert key == got["out"]["good"][2]["id"] and options == {"expirationTtl": 180 * 86400}


def test_the_download_tool_reads_what_was_kept(ran):
    from fetch_corrections import unpack
    photo, got = ran
    key, value, _ = got["kept"][0]
    value = base64.b64decode(value)
    assert b"secret" not in value  # only the known fields
    entry, back = unpack(value)
    assert back == photo and entry["image"] == f"{key}.jpg" and entry["edited"]
    assert entry["lines"] == [{"box": [1, 2, 30, 10], "turn": 11.5, "read": "ᮃᮊ", "truth": "ᮃᮊ᮪"}]
    for bad in (value.replace(b'"id":"2', b'"id":"../2'), value[: value.index(b"\n") + 1] + b"no photo", b"{}\n"):
        with pytest.raises((ValueError, KeyError)):
            unpack(bad)
