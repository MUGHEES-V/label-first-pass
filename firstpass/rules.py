"""Rules that tidy a model's first answer. Every project gets its own short list.

A rule never deletes silently: `apply` returns what was kept and, for everything dropped, which rule dropped it.
That list is what a reviewer reads to decide whether a rule is too strict.

Rules are plain data, so a project's list can live in a JSON file:

    [{"rule": "min_area", "label": "face", "pixels": 400},
     {"rule": "inside", "label": "face", "parent": "person", "share": 0.9},
     {"rule": "colour_share", "label": "face", "colour": "skin", "share": 0.12}]
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import share_inside
from .records import Box


@dataclass(frozen=True)
class Dropped:
    box: Box
    rule: str
    why: str


def skin(rgb: np.ndarray) -> np.ndarray:
    """A plain colour test for skin in YCrCb. Crude on purpose: it only has to tell a face from a poster or a screen."""
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    return (ycrcb[..., 1] >= 135) & (ycrcb[..., 1] <= 180) & (ycrcb[..., 2] >= 85) & (ycrcb[..., 2] <= 135) & (ycrcb[..., 0] >= 40)


COLOURS = {"skin": skin}


def _crop(rgb: np.ndarray, b: Box) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = max(0, int(b.x0)), max(0, int(b.y0)), min(w, int(np.ceil(b.x1))), min(h, int(np.ceil(b.y1)))
    return rgb[y0:y1, x0:x1]


def _check(rule: dict, box: Box, boxes: list[Box], rgb: np.ndarray | None) -> str | None:
    """None when the box passes, otherwise the reason it does not."""
    kind = rule["rule"]
    if kind == "min_score":
        return None if box.score >= rule["score"] else f"score {box.score:.2f} is under {rule['score']}"
    if kind == "min_area":
        return None if box.area >= rule["pixels"] else f"area {box.area:.0f} is under {rule['pixels']}"
    if kind == "max_share":
        if rgb is None:
            raise ValueError("max_share needs the picture")
        share = box.area / (rgb.shape[0] * rgb.shape[1])
        return None if share <= rule["share"] else f"covers {share:.0%} of the picture, over {rule['share']:.0%}"
    if kind == "inside":
        best = max((share_inside((box.x0, box.y0, box.x1, box.y1), (p.x0, p.y0, p.x1, p.y1)) for p in boxes if p.label == rule["parent"]), default=0.0)
        return None if best >= rule["share"] else f"only {best:.0%} inside any {rule['parent']}, under {rule['share']:.0%}"
    if kind == "colour_share":
        if rgb is None:
            raise ValueError("colour_share needs the picture")
        crop = _crop(rgb, box)
        share = float(COLOURS[rule["colour"]](crop).mean()) if crop.size else 0.0
        return None if share >= rule["share"] else f"{share:.0%} {rule['colour']} pixels, under {rule['share']:.0%}"
    raise ValueError(f"unknown rule: {kind}")


def apply(boxes: list[Box], rules: list[dict], rgb: np.ndarray | None = None) -> tuple[list[Box], list[Dropped]]:
    """Run the rules in order. A rule with a "label" looks only at boxes of that label."""
    kept, dropped = list(boxes), []
    for rule in rules:
        everything, kept = kept, []       # "inside" looks for parents among what earlier rules kept
        for box in everything:
            why = _check(rule, box, everything, rgb) if rule.get("label") in (None, box.label) else None
            if why is None:
                kept.append(box)
            else:
                dropped.append(Dropped(box, rule["rule"], why))
    return kept, dropped
