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


def box_array(shapes: list[Shape], pixel: float = 1.0) -> np.ndarray:
    """Outline boxes in the same convention as the labels. An outline runs through pixel centres, so the box it
    covers reaches half a pixel further on every side: at the working size, x0..x1 covers x0 to x1 + 1. When the
    outlines were scaled up to the full photo, `pixel` is the size of one working pixel in photo pixels."""
    if not shapes:
        return np.zeros((0, 4))
    b = np.array([s.box for s in shapes], np.float64) + 0.5
    b[:, :2] -= pixel / 2
    b[:, 2:] += pixel / 2
    return b


def working_pixel(rgb: np.ndarray, work: int) -> float:
    """The size of one pixel of the working copy, in pixels of `rgb`."""
    return max(rgb.shape[:2]) / work if work and max(rgb.shape[:2]) > work else 1.0


def pipeline(rgb: np.ndarray, settings: Settings, cup: str | Circle | None) -> list[Shape]:
    """`cup` is "hough" (found here), "none" or None (the whole photo), or a circle found some other way."""
    circle = find_dish(rgb) if cup == "hough" else None if cup in ("none", None) else cup
    return outline_dish(rgb, circle, settings, label="larva")


def saturation_otsu(rgb: np.ndarray, min_area: int = 4) -> list[Shape]:
    """The baseline: Otsu's threshold on saturation over the whole photo, one outline per blob. No cup, no
    background model, no colour range."""
    from firstpass.geometry import outlines
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    _, mask = cv2.threshold(sat, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return outlines(mask.astype(bool), "larva", 0.0, min_area=min_area)


def review(shapes: list[Shape], truth: np.ndarray, pixel: float = 1.0) -> Review:
    return compare_boxes(box_array(shapes, pixel), truth, match=0.5, accept=0.75)


def f1(r: Review) -> float:
    p, q = r.precision, r.recall
    return 2 * p * q / (p + q) if p + q else 0.0


def naming(rgb: np.ndarray, shapes: list[Shape], truth: np.ndarray, kinds: list[str], cut: float, pixel: float = 1.0) -> tuple[int, int]:
    """(right, paired): of the first-pass outlines paired with a true box, how many get the right kind by hue."""
    pairs = pair_boxes(box_array(shapes, pixel), truth, 0.5)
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
