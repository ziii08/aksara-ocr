import random

import pytest

pytest.importorskip("fontTools")
pytest.importorskip("PIL")
pytest.importorskip("scipy")
from training.generate_sequence import real_copies  # noqa: E402


def test_real_copies_caps_long_books():
    rows = [{"file": f"big/{i}.png"} for i in range(1000)] + [{"file": f"small/{i}.png"} for i in range(100)]
    copies = real_copies(rows, repeat=2, cap=250, rnd=random.Random(0))
    big, small = sum(copies[:1000]), sum(copies[1000:])
    assert small == 200                      # under the cap: every line twice
    assert abs(big - 500) < 60               # over the cap: about cap * repeat in total
    assert set(copies[:1000]) <= {0, 1}      # spread over all lines of the book
    assert real_copies(rows, 2, 0, random.Random(0)) == [2] * len(rows)   # cap 0 = off
