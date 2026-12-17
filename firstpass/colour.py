"""Naming each outline by its colour, for things that differ by colour and nothing else.

The hue is read inside the outline only, as the median, so the background around a thin thing does not move it.
"""
from __future__ import annotations

import cv2
import numpy as np

from .records import Shape


def median_hsv(rgb: np.ndarray, shape: Shape) -> tuple[float, float, float]:
    """Median hue, saturation and value inside the outline. Hue is 0 to 180 as OpenCV counts it (red 0, yellow 30,
    green 60); saturation and value are 0 to 255."""
    x0, y0, x1, y1 = (int(v) for v in shape.box)
    x1, y1 = min(rgb.shape[1], x1 + 1), min(rgb.shape[0], y1 + 1)
    x0, y0 = max(0, x0), max(0, y0)
    crop = rgb[y0:y1, x0:x1]
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(np.array(shape.points) - [x0, y0]).astype(np.int32)], 1)
    inside = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[mask > 0]
    if not inside.size:
        return float("nan"), float("nan"), float("nan")
    h, s, v = np.median(inside, axis=0)
    return float(h), float(s), float(v)


def median_hue(rgb: np.ndarray, shape: Shape) -> float:
    """Median hue inside the outline, 0 to 180 as OpenCV counts it (red 0, yellow 30, green 60)."""
    return median_hsv(rgb, shape)[0]


def by_colour(rgb: np.ndarray, shapes: list[Shape], hue_low: float, hue_high: float, min_saturation: float) -> list[Shape]:
    """Only the outlines whose median hue lies in [hue_low, hue_high] and whose median saturation is at least
    `min_saturation`. Paper labels, grey dust and pen marks fail it; coloured things pass."""
    out = []
    for s in shapes:
        h, sat, _ = median_hsv(rgb, s)
        if hue_low <= h <= hue_high and sat >= min_saturation:
            out.append(s)
    return out


def name_by_hue(rgb: np.ndarray, shapes: list[Shape], cut: float, below: str, above: str) -> list[Shape]:
    """Each outline labelled `below` when its median hue is under `cut`, otherwise `above`."""
    out = []
    for s in shapes:
        h = median_hue(rgb, s)
        out.append(Shape(below if h < cut else above, s.points, s.score, s.source))
    return out
