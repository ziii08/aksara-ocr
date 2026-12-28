"""aksara_ocr.download against a local server that drops connections."""
import hashlib
import http.server
import threading

import pytest

import aksara_ocr.download as fm
from aksara_ocr import models

DATA = bytes(range(256)) * 2000


@pytest.fixture
def server(monkeypatch, tmp_path):
    """Serves DATA; `cut` = number of answers that stop halfway, `ranges` = honour Range."""
    state = {"cut": 0, "ranges": True, "asked": [], "status": None}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range")
            state["asked"].append(rng)
            if state["status"]:
                self.send_error(state["status"])
                return
            start = int(rng[6:-1]) if rng and state["ranges"] else 0
            if start >= len(DATA):
                self.send_error(416)
                return
            body = DATA[start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if state["cut"]:
                state["cut"] -= 1
                body = body[: len(body) // 2]
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    real = fm.download
    monkeypatch.setattr(fm, "download", lambda url, part: real(f"http://127.0.0.1:{srv.server_port}/f", part))
    monkeypatch.setattr(fm, "PAUSE", 0)
    yield state
    srv.shutdown()


def get(tmp_path, digest=None):
    return fm.fetch("v0", "f", digest or hashlib.sha256(DATA).hexdigest(), tmp_path / "f")


def test_goes_on_where_it_stopped(server, tmp_path):
    server["cut"] = 2
    assert get(tmp_path)
    assert (tmp_path / "f").read_bytes() == DATA
    assert server["asked"] == [None, f"bytes={len(DATA) // 2}-", f"bytes={len(DATA) * 3 // 4}-"]


def test_starts_over_when_the_server_ignores_ranges(server, tmp_path):
    server.update(cut=1, ranges=False)
    assert get(tmp_path)
    assert (tmp_path / "f").read_bytes() == DATA


def test_uses_a_complete_part_file(server, tmp_path):
    (tmp_path / "f.part").write_bytes(DATA)
    assert get(tmp_path)


def test_gives_up_after_the_last_try(server, tmp_path):
    server["cut"] = 99
    with pytest.raises(ConnectionError):
        get(tmp_path)
    assert len(server["asked"]) == fm.ATTEMPTS
    assert not (tmp_path / "f").exists()


def test_missing_file_is_not_retried(server, tmp_path):
    server["status"] = 404
    with pytest.raises(fm.urllib.error.HTTPError):
        get(tmp_path)
    assert len(server["asked"]) == 1


def test_wrong_checksum_is_deleted(server, tmp_path):
    assert not get(tmp_path, "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_a_set_lands_where_the_package_looks(server, tmp_path, monkeypatch):
    monkeypatch.setattr(models, "ROOT", tmp_path / "site-packages")  # installed: no pyproject.toml beside it
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("AKSARA_MODELS", raising=False)
    monkeypatch.setattr(models.os, "name", "posix")
    monkeypatch.chdir(tmp_path)
    digest = hashlib.sha256(DATA).hexdigest()
    names = ("aksara_jawa_ocr.tflite", "labels_jawa.json")
    monkeypatch.setitem(fm.RELEASES, "t", {"tag": "t", "info": {"label": "T"}, "files": dict.fromkeys(names, digest)})
    models.model_sets.cache_clear()
    try:
        assert models.model_sets() == {}
        assert fm.fetch_set("t")
        found = models.model_sets()["t"]
        assert found["path"] == tmp_path / "cache" / "aksara-ocr" / "models" / "t"
        assert (found["label"], found["scripts"]) == ("T", ["jawa"])
    finally:
        models.model_sets.cache_clear()
