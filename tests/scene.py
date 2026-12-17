"""A drawn dish with a bright glass rim and blobs on it, with the exact mask of every blob known."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Dish:
    rgb: np.ndarray
    numbered: np.ndarray       # 0 is nothing, 1.. are the blobs
    centre: tuple[int, int]
    radius: int

    @property
    def count(self) -> int:
        return int(self.numbered.max())


def dish(size: int = 400, blobs: int = 25, seed: int = 0, rim: bool = True) -> Dish:
    rng = np.random.default_rng(seed)
    cx, cy, r = size // 2 + 6, size // 2 - 4, int(size * 0.42)
    yy, xx = np.mgrid[:size, :size]
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    rgb = np.full((size, size, 3), 25.0)
    agar = np.array([196.0, 172, 120]) + 18 * (xx / size - 0.5)[..., None]       # uneven light across the dish
    rgb[inside] = agar[inside]
    numbered, placed, tries = np.zeros((size, size), np.int32), [], 0
    while len(placed) < blobs and tries < 5000:
        tries += 1
        a, d = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.8) * r
        x, y, rad = int(cx + d * np.cos(a)), int(cy + d * np.sin(a)), int(rng.integers(4, 9))
        if any((x - px) ** 2 + (y - py) ** 2 < (rad + pr + 4) ** 2 for px, py, pr in placed):
            continue
        placed.append((x, y, rad))
        cv2.circle(numbered, (x, y), rad, len(placed), -1)
    rgb[numbered > 0] = [238, 232, 205]
    if rim:
        ring = np.zeros((size, size), np.uint8)
        cv2.circle(ring, (cx, cy), r, 255, max(3, size // 80))
        for a in rng.uniform(0, 2 * np.pi, 40):            # glints on the glass
            cv2.circle(ring, (int(cx + (r - 6) * np.cos(a)), int(cy + (r - 6) * np.sin(a))), 3, 255, -1)
        rgb[ring > 0] = [250, 250, 250]
    rgb = cv2.GaussianBlur(rgb, (0, 0), 0.8) + rng.normal(0, 2.0, rgb.shape)
    return Dish(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), numbered, (cx, cy), r)
