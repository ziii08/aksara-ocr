import importlib.util
import itertools
import json
import sys
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import numpy as np
import pytest

from aksara_ocr import scan_labels

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("PIL")


@pytest.fixture(scope="module")
def tools():
    sys.path.insert(0, str(ROOT / "tools"))
    out = {}
    for name in ("label_review", "clean_labels", "review_page"):
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
        out[name] = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(out[name])
    return out


def test_corrections_are_applied_and_unsure_lines_left_out(tmp_path):
    rows = [{"file": "a", "text": "ꦲꦤ"}, {"file": "b", "text": "ꦕꦫ"}, {"file": "c", "text": "ꦏꦢ"}]
    (tmp_path / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert scan_labels.load(tmp_path, "val") == rows     # no corrections file
    n = scan_labels.write_corrections(tmp_path / "val_corrections.jsonl", rows, {"a": "ꦲꦤ", "b": "ꦕꦫ꧈"}, {"c"})
    assert n == 2                                        # only what differs is written
    assert scan_labels.load(tmp_path, "val") == [rows[0], {"file": "b", "text": "ꦕꦫ꧈"}]
    assert scan_labels.load(tmp_path, "val", corrected=False) == rows


def test_pages_with_the_text_of_a_training_book_are_not_used(tmp_path):
    rows = [{"file": f"b/b_{page}_01.png", "text": "ꦲꦤ"} for page in (7, 8, 70)]
    (tmp_path / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "val_left_out.json").write_text(json.dumps({"b/b_7_": "why", "b/b_8_": "why"}))
    assert scan_labels.load(tmp_path, "val") == scan_labels.load(tmp_path, "val", corrected=False) == rows[2:]


def test_development_text_is_not_training_text():
    sys.path.insert(0, str(ROOT / "tools" / "real_lines"))
    pytest.importorskip("cv2")
    from pack_lines import LETTERS, leaks, without_twins

    folder = ROOT / "data" / "jawa" / "real_lines"
    train, val = scan_labels.load(folder, "train"), scan_labels.load(folder, "val")
    assert len(train) - len(without_twins(train, val)) <= 5  # five common phrases of ten letters
    line = "ꦲꦤꦕꦫꦏꦢꦠꦱꦮꦭꦥꦝꦗꦪꦚ"
    assert without_twins([{"text": line[3:]}, {"text": line[5:]}], [{"text": line}]) == []
    assert without_twins([{"text": line[6:]}], [{"text": line}]) == [{"text": line[6:]}]
    assert not leaks(line, set(), LETTERS)


def test_published_corrections_match_their_labels():
    folder = ROOT / "data" / "jawa" / "real_lines"
    for path in folder.glob("*_corrections.jsonl"):
        split = path.name.removesuffix("_corrections.jsonl")
        text = {r["file"]: r["text"] for r in scan_labels.read_jsonl(folder / f"{split}.jsonl")}
        for r in scan_labels.read_jsonl(path):
            assert r["file"] in text
            assert r.get("unsure") or (r["text"] and r["text"] != text[r["file"]])


def test_regions_merge_the_places_where_any_model_differs(tools):
    lr = tools["label_review"]
    split = lr.CLUSTER.findall
    gt, one, two = split("ꦲꦤ꧀ꦠꦶꦏꦺꦴꦫ"), split("ꦲꦤ꧀ꦢꦶꦏꦺꦴꦫ"), split("ꦲꦤ꧀ꦠꦶꦏꦺꦴꦫ꧈")
    assert gt == ["ꦲ", "ꦤ꧀ꦠꦶ", "ꦏꦺꦴ", "ꦫ"]            # a pasangan and its marks stay with the letter
    found = lr.regions(gt, [one, two])
    assert found == [(1, 2, ["ꦤ꧀ꦢꦶ", "ꦤ꧀ꦠꦶ"]), (4, 4, ["", "꧈"])]
    assert lr.replace_regions(gt, [(4, 4, "꧈"), (1, 2, "ꦤ꧀ꦢꦶ")]) == "ꦲꦤ꧀ꦢꦶꦏꦺꦴꦫ꧈"


@pytest.mark.parametrize("ids", [[0], [0, 1], [0, 0], [1, 0, 1], []])
def test_ctc_log_prob_sums_all_alignments(tools, ids):
    probs = np.random.default_rng(1).dirichlet(np.ones(3), size=5)   # 5 frames, labels 0 and 1, blank 2
    total = 0.0
    for path in itertools.product(range(3), repeat=5):
        if [k for k, _ in itertools.groupby(path) if k != 2] == ids:
            total += np.prod(probs[range(5), path])
    assert tools["clean_labels"].ctc_log_prob(np.log(probs), ids, 2) == pytest.approx(np.log(total))


def test_reviewers_who_disagree_leave_the_place_unsure(tools):
    first, second = {"0": "A", "1": "?", "2": "A", "3": "B", "4": "?"}, {"0": "B", "1": "B", "2": "x", "3": "B", "4": "x"}
    assert tools["label_review"].combine([first, second]) == {"0": "?", "1": "B", "2": "A", "3": "B", "4": "?"}
    assert tools["label_review"].combine([first]) == first


def test_review_page_asks_the_unsure_items_and_saves_answers(tools, tmp_path):
    page = tools["review_page"]
    items = [{"kind": kind} for kind in ("review", "review", "review", "control")]
    answers = {"0": "?", "1": "A", "2": "=text", "3": "?"}
    assert sorted(page.choose(items, answers, 5, 0)) == [0, 1]  # no control, no item answered with its own text

    class Handler(page.Handler):
        cards = [{"id": 0, "options": ["b", "a"]}, {"id": 1, "options": ["b", "a"]}]
        out = tmp_path / "human.json"

    def post(body, ctype="application/json"):
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/api/answer", json.dumps(body).encode(),
                                         {"Content-Type": ctype})
        try:
            return urllib.request.urlopen(request, timeout=5).status
        except urllib.error.HTTPError as error:
            return error.code

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert post({"id": 0, "answer": "B"}) == 200
        assert post({"id": 1, "answer": "x"}) == 200  # none of them, which must not delete the letters
        assert json.loads(Handler.out.read_text())["1"] == "x"
        assert post({"id": 1, "answer": "A"}) == 200
        assert post({"id": 1, "answer": "C"}) == 400  # only two options
        assert post({"id": 1, "answer": ""}) == 400
        assert post({"id": 7, "answer": "A"}) == 400
        assert post({"id": 1, "answer": "B"}, "text/plain") == 404  # what a form on another site can send
    finally:
        server.shutdown()
        server.server_close()
    human = json.loads(Handler.out.read_text())
    assert human == {"0": "B", "1": "A"}
    assert page.report(answers, human) == ("2 answered; 1 unsure items decided; "
                                           "same answer as the first reviewer on 1 of 1 check items")
