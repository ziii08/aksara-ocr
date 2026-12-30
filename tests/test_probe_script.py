"""Script "auto" on pages of several lines: the wrong model reads only what may still go to it."""
import numpy as np
import pytest

from aksara_ocr import pipeline


class Model:
    h, w = 64, 512

    def __init__(self, script, sure):
        self.script, self.sure = script, sure

    def preprocess(self, line):
        return line


@pytest.fixture
def read(monkeypatch):
    """read(jawa, sunda): how sure each model is of each line -> the lines each has read, and the results."""
    def run(jawa, sunda):
        models, done = {"jawa": Model("jawa", jawa), "sunda": Model("sunda", sunda)}, {"jawa": [], "sunda": []}
        spans = [(20 * n, 20 * n + 20 - n) for n in range(len(jawa))]  # the first lines are the largest

        def read_lines(work):
            out = []
            for ocr, x in work:
                n = int(x[0, 0]) - 1
                done[ocr.script].append(n)
                out.append(ocr.sure[n])
            return out

        def put_together(ocr, page, lines, reads, *_):
            rows = [{"_row": n, "conf": ocr.sure[n], "text": "x", "box": [0, n, 1, 1], "aksara": 1.0} for n in sorted(reads)]
            return {"script": ocr.script, "lines": rows, "text": "", "conf": float(np.mean([r["conf"] for r in rows] or [0]))}

        monkeypatch.setattr(pipeline, "clean_page", lambda *_: ((None, 0, 0, False), spans, None, None))
        monkeypatch.setattr(pipeline, "page_lines", lambda *_: [(np.full((1, 40), n + 1), [(0, 40)]) for n in range(len(jawa))])
        monkeypatch.setattr(pipeline, "get_model", lambda _, s: models[s])
        monkeypatch.setattr(pipeline, "read_lines", read_lines)
        monkeypatch.setattr(pipeline, "_reading", lambda _, pieces: (pieces[0], "x"))
        monkeypatch.setattr(pipeline, "_put_together", put_together)
        res = pipeline.read_page(None, "auto", ["jawa", "sunda"], "set", "auto", (), True, False)
        assert all(len(v) == len(set(v)) for v in done.values()), "a line was read twice"
        assert not any("_row" in line for line in res["lines"])
        return {k: sorted(v) for k, v in done.items()}, res
    return run


def test_two_clear_lines_tell_the_script(read):
    done, res = read([0.5] * 6, [0.99] * 6)
    assert done == {"jawa": [0, 1], "sunda": [0, 1, 2, 3, 4, 5]} and res["script"] == "sunda"


def test_one_line_is_enough_when_there_is_no_more(read):
    done, res = read([0.99], [0.5])
    assert done == {"jawa": [0], "sunda": [0]} and res["script"] == "jawa" and res["auto"] == {"jawa": 0.99, "sunda": 0}


def test_the_other_model_gets_the_doubtful_lines(read):
    done, res = read([0.99, 0.99, 0.99, 0.99, 0.6, 0.85], [0.5, 0.5, 0.5, 0.5, 0.95, 0.4])
    assert done["sunda"] == [0, 1, 4, 5] and res["script"] == "jawa"
    assert [line["script"] for line in res["lines"]] == ["jawa"] * 4 + ["sunda", "jawa"]


@pytest.mark.parametrize("jawa, sunda", [
    ([0.8] * 5, [0.7] * 5),  # nobody is sure
    ([0.99, 0.5, 0.99, 0.5, 0.99], [0.5, 0.99, 0.5, 0.99, 0.5]),  # the page mixes both
])
def test_otherwise_both_read_everything(read, jawa, sunda):
    done, _ = read(jawa, sunda)
    assert done["jawa"] == done["sunda"] == list(range(len(jawa)))
