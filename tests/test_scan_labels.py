import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from aksara_ocr import scan_labels

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("PIL")


@pytest.fixture(scope="module")
def tools():
    sys.path.insert(0, str(ROOT / "tools"))
    out = {}
    for name in ("label_review", "clean_labels"):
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
