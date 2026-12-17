"""One first pass on one photo, and how much a reviewer would have to fix. Shared by tune.py and evaluate.py."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

from firstpass.colour import median_hue                            # noqa: E402
from firstpass.dish import Circle, Settings, find_dish, outline_dish  # noqa: E402
from firstpass.records import Shape                                # noqa: E402
from firstpass.review import Review, compare_boxes, pair_boxes     # noqa: E402


def box_array(shapes: list[Shape]) -> np.ndarray:
    """Outline boxes in the same convention as the labels: an outline through pixel centres x0..x1 covers the
    pixels x0 to x1 inclusive, so the box runs from x0 to x1 + 1."""
    if not shapes:
        return np.zeros((0, 4))
    b = np.array([s.box for s in shapes], np.float64)
    b[:, 2:] += 1.0
    return b


def pipeline(rgb: np.ndarray, settings: Settings, cup: str | Circle | None) -> list[Shape]:
    """`cup` is "hough" (found here), None (the whole photo) or a circle found some other way."""
    circle = find_dish(rgb) if cup == "hough" else cup
    return outline_dish(rgb, circle, settings, label="larva")


def saturation_otsu(rgb: np.ndarray, min_area: int = 4) -> list[Shape]:
    """The baseline: Otsu's threshold on saturation over the whole photo, one outline per blob. No cup, no
    background model, no colour range."""
    from firstpass.geometry import outlines
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    _, mask = cv2.threshold(sat, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return outlines(mask.astype(bool), "larva", 0.0, min_area=min_area)


def review(shapes: list[Shape], truth: np.ndarray) -> Review:
    return compare_boxes(box_array(shapes), truth, match=0.5, accept=0.75)


def f1(r: Review) -> float:
    p, q = r.precision, r.recall
    return 2 * p * q / (p + q) if p + q else 0.0


def naming(rgb: np.ndarray, shapes: list[Shape], truth: np.ndarray, kinds: list[str], cut: float) -> tuple[int, int]:
    """(right, paired): of the first-pass outlines paired with a true box, how many get the right kind by hue."""
    pairs = pair_boxes(box_array(shapes), truth, 0.5)
    right = 0
    for i, j, _ in pairs:
        guess = "orange" if median_hue(rgb, shapes[i]) < cut else "yellow"
        right += guess == kinds[j]
    return right, len(pairs)


def hues(rgb: np.ndarray, shapes: list[Shape], truth: np.ndarray, kinds: list[str]) -> list[tuple[float, str]]:
    """(median hue, true kind) for every paired outline: what the hue cut is chosen from."""
    return [(median_hue(rgb, shapes[i]), kinds[j]) for i, j, _ in pair_boxes(box_array(shapes), truth, 0.5)]


def count_error(r: Review) -> float:
    """How far the number of outlines is from the true count, as a share of the true count."""
    return abs(r.first_pass - r.truth) / max(1, r.truth)
