"""Between masks and outlines."""
from __future__ import annotations

import cv2
import numpy as np

from .records import Shape


def outlines(mask: np.ndarray, label: str, tolerance: float = 0.0, min_area: int = 1, score: float = 1.0) -> list[Shape]:
    """One outline for every connected blob of a mask. Holes are filled: the formats written here have no holes.

    `tolerance` is how far, in pixels, the simplified outline may stray from the true one. Zero keeps every corner.
    """
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in found:
        if tolerance > 0:
            c = cv2.approxPolyDP(c, tolerance, True)
        if len(c) < 3 or cv2.contourArea(c) < min_area:
            continue
        out.append(Shape(label, tuple((float(x), float(y)) for x, y in c.reshape(-1, 2)), score))
    return out


def fill(shape: Shape, height: int, width: int) -> np.ndarray:
    """The outline as a mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(np.array(shape.points)).astype(np.int32)], 1)
    return mask.astype(bool)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    either = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / either) if either else 0.0


def share_inside(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    """How much of the box `inner` lies inside the box `outer`, 0 to 1."""
    w = min(inner[2], outer[2]) - max(inner[0], outer[0])
    h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return max(0.0, w) * max(0.0, h) / area if area > 0 else 0.0
