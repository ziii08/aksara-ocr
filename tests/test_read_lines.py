"""Lines are read several at a time, each by an interpreter of its own, and come back in order."""
import threading
import time

import numpy as np
import pytest

from aksara_ocr import recognizer


class Model:
    def __init__(self):
        self.running = self.most = 0
        self.lock = threading.Lock()

    def probs(self, x):
        with self.lock:
            self.running += 1
            self.most = max(self.most, self.running)
        time.sleep(0.02 / (1 + x[0]))  # later lines are ready first
        with self.lock:
            self.running -= 1
        return x * 2


@pytest.mark.parametrize("workers", [1, 3])
def test_order_and_number_at_once(monkeypatch, workers):
    monkeypatch.setattr(recognizer, "WORKERS", workers)
    model = Model()
    out = recognizer.read_lines((model, np.array([i])) for i in range(9))
    assert [int(y[0]) for y in out] == [2 * i for i in range(9)]
    assert model.most == workers


def test_each_thread_has_its_own_interpreter():
    class Interpreter:
        def set_tensor(self, _, x):
            self.x = x

        def invoke(self):
            seen = self.x
            time.sleep(0.01)
            assert self.x is seen, "used by two threads at once"

        def get_tensor(self, _):
            return self.x[..., 0]

    ocr = recognizer.OCR.__new__(recognizer.OCR)
    ocr.h, ocr.w, ocr.inp, ocr.out, ocr.idle = 2, 3, {"index": 0}, {"index": 1}, []
    ocr._interpreter = Interpreter
    out = recognizer.read_lines((ocr, np.full((2, 3), 255 * i, np.float32)) for i in range(12))
    assert [round(float(y[0, 0])) for y in out] == list(range(12))
    assert len(ocr.idle) <= max(1, recognizer.WORKERS)
