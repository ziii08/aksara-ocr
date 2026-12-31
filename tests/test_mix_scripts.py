"""Pages read by both models: which lines of the less confident one are kept."""
from aksara_ocr.pipeline import mix_scripts


def line(y, text, conf=0.95):
    return {"_row": y, "box": [0, y, 100, 20], "text": text, "conf": conf, "aksara": 0.9}


def page(script, *lines):
    return {"script": script, "conf": 0.9, "lines": list(lines), "text": "\n".join(x["text"] for x in lines)}


SUNDA = page("sunda", line(40, "\u1b9e\u1bab\u1b94\u1bab"))


def test_a_scrap_only_the_other_model_kept_is_left_out():
    scrap = "\ua9d0\ua9ab\ua9bf"  # digit 0, ra, cakra: what a Latin caption gave
    assert mix_scripts(SUNDA, page("jawa", line(0, scrap))) is SUNDA


def test_letters_below_another_do_not_count():
    assert mix_scripts(SUNDA, page("jawa", line(0, "\ua98f\ua9c0\ua98f\ua9c0\ua98f"))) is SUNDA


def test_a_word_only_the_other_model_kept_is_added():
    word = "\ua995\ua9ab\ua98f\ua9a4\ua9c0"  # carakan
    out = mix_scripts(SUNDA, page("jawa", line(0, word)))
    assert [x["text"] for x in out["lines"]] == [word, SUNDA["lines"][0]["text"]]
    assert out["scripts"] == ["jawa", "sunda"]


def test_an_unsure_word_is_left_out():
    assert mix_scripts(SUNDA, page("jawa", line(0, "\ua995\ua9ab\ua98f\ua9a4", conf=0.6))) is SUNDA


def test_a_line_goes_to_the_surest_of_the_other_models():
    unsure = page("sunda", line(40, "\u1b9e\u1bab\u1b94\u1bab", conf=0.5))
    jawa, bali = line(40, "\ua995\ua9ab\ua98f", conf=0.9), line(40, "\u1b13\u1b2d\u1b13", conf=0.97)
    out = mix_scripts(unsure, page("jawa", jawa), page("bali", bali))
    assert [x["script"] for x in out["lines"]] == ["bali"]
    assert out["scripts"] == ["bali"]


def test_one_model_alone_needs_no_mixing():
    assert mix_scripts(SUNDA) is SUNDA
