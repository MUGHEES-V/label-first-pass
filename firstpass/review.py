"""How much work is left after a first pass?

Two sets of outlines for the same picture are compared: the first pass, and the truth (ground-truth labels, or the
file a reviewer saved after correcting the first pass). Each true shape is paired with at most one first-pass shape.

    accepted   paired, overlap at least `accept`: the reviewer leaves it alone
    adjusted   paired, overlap from `match` up to `accept`: the reviewer drags some points
    deleted    first-pass shapes with no partner: the reviewer deletes them
    added      true shapes with no partner: the reviewer draws them

Corrections = adjusted + deleted + added. Labelling from nothing costs one drawing per true shape, so the first
pass saves work when corrections are fewer than the true shapes. A deletion is one click and a drawing is many, so
the three counts are reported separately and never hidden in one number.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .records import Shape


@dataclass(frozen=True)
class Review:
    accepted: int
    adjusted: int
    deleted: int
    added: int

    @property
    def truth(self) -> int:
        return self.accepted + self.adjusted + self.added

    @property
    def first_pass(self) -> int:
        return self.accepted + self.adjusted + self.deleted

    @property
    def corrections(self) -> int:
        return self.adjusted + self.deleted + self.added

    @property
    def recall(self) -> float:
        return (self.accepted + self.adjusted) / self.truth if self.truth else 1.0

    @property
    def precision(self) -> float:
        return (self.accepted + self.adjusted) / self.first_pass if self.first_pass else 1.0

    def __add__(self, other: "Review") -> "Review":
        return Review(self.accepted + other.accepted, self.adjusted + other.adjusted, self.deleted + other.deleted, self.added + other.added)

    def to_dict(self) -> dict:
        return {"accepted": self.accepted, "adjusted": self.adjusted, "deleted": self.deleted, "added": self.added}


def number(shapes: list[Shape], height: int, width: int) -> np.ndarray:
    """Every pixel gets the number of the shape that covers it, counted from 1; 0 is nothing. Where two shapes of
    one set overlap, the later one wins."""
    out = np.zeros((height, width), dtype=np.int32)
    for n, s in enumerate(shapes, start=1):
        cv2.fillPoly(out, [np.rint(np.array(s.points)).astype(np.int32)], n)
    return out


def pair(first: np.ndarray, truth: np.ndarray, match: float = 0.5) -> list[tuple[int, int, float]]:
    """Pairs (first-pass number, truth number, overlap) from two numbered maps, best overlaps first, each used once."""
    both = (first > 0) & (truth > 0)
    if not both.any():
        return []
    width = int(truth.max()) + 1
    codes, shared = np.unique(first[both].astype(np.int64) * width + truth[both], return_counts=True)
    size_first, size_truth = np.bincount(first.ravel()), np.bincount(truth.ravel())
    a, b = codes // width, codes % width
    overlap = shared / (size_first[a] + size_truth[b] - shared)
    pairs, used_a, used_b = [], set(), set()
    for i in np.argsort(-overlap, kind="stable"):
        if overlap[i] < match:
            break
        if a[i] in used_a or b[i] in used_b:
            continue
        used_a.add(int(a[i]))
        used_b.add(int(b[i]))
        pairs.append((int(a[i]), int(b[i]), float(overlap[i])))
    return pairs


def compare_maps(first: np.ndarray, truth: np.ndarray, match: float = 0.5, accept: float = 0.8) -> Review:
    pairs = pair(first, truth, match)
    accepted = sum(1 for _, _, o in pairs if o >= accept)
    n_first, n_truth = len(np.unique(first[first > 0])), len(np.unique(truth[truth > 0]))
    return Review(accepted, len(pairs) - accepted, n_first - len(pairs), n_truth - len(pairs))


def compare(first: list[Shape], truth: list[Shape], height: int, width: int, match: float = 0.5, accept: float = 0.8) -> Review:
    """Shapes are compared whatever their labels; filter by label first if labels matter."""
    return compare_maps(number(first, height, width), number(truth, height, width), match, accept)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Overlap of every box in `a` with every box in `b`, both (n, 4) as x0, y0, x1, y1."""
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    both = w * h
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return both / np.maximum(area_a[:, None] + area_b[None, :] - both, 1e-12)


def pair_boxes(first: np.ndarray, truth: np.ndarray, match: float = 0.5) -> list[tuple[int, int, float]]:
    """Pairs (first-pass index, truth index, overlap), best overlaps first, each box used once. Boxes can overlap
    each other freely, which the numbered maps above cannot show, so dense labels are compared this way."""
    if len(first) == 0 or len(truth) == 0:
        return []
    overlap = box_iou(first, truth)
    i, j = np.nonzero(overlap >= match)
    order = np.argsort(-overlap[i, j], kind="stable")
    pairs, used_i, used_j = [], set(), set()
    for k in order:
        a, b = int(i[k]), int(j[k])
        if a in used_i or b in used_j:
            continue
        used_i.add(a)
        used_j.add(b)
        pairs.append((a, b, float(overlap[a, b])))
    return pairs


def compare_boxes(first: np.ndarray, truth: np.ndarray, match: float = 0.5, accept: float = 0.75) -> Review:
    pairs = pair_boxes(first, truth, match)
    accepted = sum(1 for _, _, o in pairs if o >= accept)
    return Review(accepted, len(pairs) - accepted, len(first) - len(pairs), len(truth) - len(pairs))
