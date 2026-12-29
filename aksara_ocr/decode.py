"""CTC decoding: greedy, and a prefix beam search restricted to text that can be written.

The recognizer outputs, for each of its 128 steps, a probability for every label plus blank.
Greedy decoding takes the best label per step. Now and then that spells something no font can
draw (a pangkon after a vowel sign, two finals on one letter, a vowel sign with no letter...,
see orthography.check). `constrained_beam` then looks for the most probable labelling that is
valid, using the same probabilities, so the image still decides: it only chooses among readings
the model itself finds likely. Valid greedy readings are never touched.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

NEG = -1e30


def _lse(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


def greedy(probs: np.ndarray, blank: int, n_labels: int) -> list[tuple[int, int]]:
    """(label index, step) of every label the greedy path emits."""
    out, prev = [], -1
    for t, idx in enumerate(probs.argmax(axis=1)):
        idx = int(idx)
        if idx != blank and idx != prev and idx < n_labels:
            out.append((idx, t))
        prev = idx
    return out


def align(probs: np.ndarray, blank: int, labels: tuple[int, ...]) -> list[int]:
    """The step where each label is clearest, on the most probable path that spells `labels` (Viterbi)."""
    states = [blank]
    for k in labels:
        states += [k, blank]
    logp = np.log(np.maximum(probs, 1e-12))[:, states]
    T, n = logp.shape
    idx = np.arange(n)
    # a label may follow the one before it directly, unless they are the same
    skip = np.array([i >= 2 and i % 2 == 1 and states[i] != states[i - 2] for i in range(n)])
    score = np.full(n, NEG)
    score[:2] = logp[0, :2]
    came = np.zeros((T, n), int)
    for t in range(1, T):
        options = np.stack([score, np.r_[NEG, score[:-1]], np.where(skip, np.r_[NEG, NEG, score[:-2]][:n], NEG)])
        came[t] = options.argmax(axis=0)
        score = options[came[t], idx] + logp[t]
    at = n - 1 if n == 1 or score[-1] >= score[-2] else n - 2
    best: dict[int, int] = {}
    for t in range(T - 1, -1, -1):
        if at % 2 and (at not in best or logp[t, at] >= logp[best[at], at]):
            best[at] = t
        at -= int(came[t, at])
    return [best[i] for i in range(1, n, 2)]


class _Prefix:
    """The beginning of a labelling. Each is made and judged once, however many steps it stays in the beam."""
    __slots__ = ("labels", "last", "longer")

    def __init__(self, labels: tuple[int, ...], last: int | None):
        self.labels, self.last = labels, last
        self.longer: dict[int, _Prefix | None] = {}

    def then(self, k: int, accept: Callable[[tuple[int, ...]], bool]) -> _Prefix | None:
        """This prefix and one more label; None when that is not accepted."""
        if k not in self.longer:
            labels = self.labels + (k,)
            self.longer[k] = _Prefix(labels, k) if accept(labels) else None
        return self.longer[k]


def constrained_beam(probs: np.ndarray, blank: int, accept: Callable[[tuple[int, ...]], bool],
                     beam: int = 12, topk: int = 6, min_prob: float = 1e-4) -> list[tuple[int, int]] | None:
    """Most probable labelling whose every prefix passes `accept` (CTC prefix beam search).

    accept(prefix) must be monotone: once a prefix is rejected, no continuation of it is valid.
    Returns (label index, step where it is clearest) or None when no valid labelling survived."""
    logp = np.log(np.maximum(probs, 1e-12)).tolist()
    likely = np.argsort(probs, axis=1)[:, ::-1][:, :topk].tolist()
    root = _Prefix((), None)
    # prefix -> (log p ending in blank, log p ending in its last label)
    beams: dict[_Prefix, list[float]] = {root: [0.0, NEG]}
    for t, row in enumerate(logp):
        cand = [(k, row[k]) for k in likely[t] if k != blank and probs[t, k] >= min_prob]
        nxt: dict[_Prefix, list[float]] = {}
        for prefix, (pb, pnb) in beams.items():
            total = _lse(pb, pnb)
            # stay: blank, or repeat the last label without a blank in between
            e = nxt.setdefault(prefix, [NEG, NEG])
            e[0] = _lse(e[0], total + row[blank])
            if prefix is not root:
                e[1] = _lse(e[1], pnb + row[prefix.last])
            for k, p in cand:
                new = prefix.then(k, accept)
                if new is None:
                    continue
                e = nxt.setdefault(new, [NEG, NEG])
                # the same label again only counts as new after a blank
                e[1] = _lse(e[1], (pb if k == prefix.last else total) + p)
        beams = dict(sorted(nxt.items(), key=lambda kv: -_lse(*kv[1]))[:beam])
    best = max(beams.items(), key=lambda kv: _lse(*kv[1]), default=None)
    if best is None:
        return None
    labels = best[0].labels
    return list(zip(labels, align(probs, blank, labels)))
