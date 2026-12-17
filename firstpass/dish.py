"""Things in a dish, outlined with plain image processing.

Hundreds of small things on an even background is the case where a detector is the wrong tool: there are too many
for it to list, and every one of them is simply "not the background". So the dish is found once, its bright rim is
cut away by shrinking the circle, the background inside is estimated from the picture itself, and whatever differs
from it enough is outlined.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

from .colour import by_colour
from .geometry import outlines
from .records import Box, Shape


@dataclass(frozen=True)
class Settings:
    shrink: float = 0.10        # the dish circle is made this much smaller (share of its radius) to lose the rim
    blur: float = 0.12          # the background is the picture blurred over this share of the dish radius
    threshold: float = 4.0      # how far from the background a pixel must be, in units of the background's own noise
    floor: float = 6.0          # and never less than this, in CIELAB units
    open: float = 0.004         # specks narrower than this share of the dish radius are removed
    min_area: float = 0.00005   # blobs under this share of the dish area are dropped
    split: bool = False         # cut touching blobs apart at their narrow necks
    neck: float = 0.0           # seeds for the cut are at least this share of the dish radius apart; 0 means twice `open`
    tolerance: float = 1.0      # how far the outline may stray from the mask, in pixels of the photo
    work: int = 0               # work on a copy whose longer side is this many pixels; 0 works at full size
    hue_low: float = 0.0        # keep only outlines whose median hue (OpenCV, 0 to 180) is at least this
    hue_high: float = 180.0     # and at most this
    min_saturation: float = 0.0 # and whose median saturation (0 to 255) is at least this; the defaults keep everything

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    r: float

    def mask(self, height: int, width: int, shrink: float = 0.0) -> np.ndarray:
        yy, xx = np.ogrid[:height, :width]
        return (xx - self.x) ** 2 + (yy - self.y) ** 2 <= (self.r * (1.0 - shrink)) ** 2

    def box(self, label: str = "dish") -> Box:
        return Box(label, self.x - self.r, self.y - self.r, self.x + self.r, self.y + self.r)

    @staticmethod
    def from_box(b: Box) -> "Circle":
        """The circle inside a box, as a model that answers with boxes would give it."""
        return Circle((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, min(b.x1 - b.x0, b.y1 - b.y0) / 2)


def fit_circle(x: np.ndarray, y: np.ndarray) -> Circle:
    """The least-squares circle through points (the algebraic fit of Kasa)."""
    a = np.column_stack([x, y, np.ones_like(x)])
    c, *_ = np.linalg.lstsq(a, x * x + y * y, rcond=None)
    cx, cy = c[0] / 2, c[1] / 2
    return Circle(float(cx), float(cy), float(np.sqrt(max(c[2] + cx * cx + cy * cy, 0.0))))


def refine(rgb: np.ndarray, rough: Circle, search: float = 0.08, rays: int = 180) -> Circle:
    """The rough circle moved onto the dish's edge at full size.

    Along each of `rays` lines from the centre, the strongest change in brightness within `search` of the rough radius
    is taken as a point on the edge; a circle is fitted to those points, the worst fifth is dropped as glints or
    things lying on the edge, and the circle is fitted again. Against a dark surround the strongest change is the
    outside of the glass, so the circle found is the dish's outer edge, and `Settings.shrink` has to cover the rim.
    """
    grey = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
    h, w = grey.shape
    radii = np.linspace(rough.r * (1 - search), rough.r * (1 + search), max(16, int(2 * search * rough.r)))
    angles = np.linspace(0, 2 * np.pi, rays, endpoint=False)
    xs = rough.x + np.outer(np.cos(angles), radii)
    ys = rough.y + np.outer(np.sin(angles), radii)
    ok = (xs >= 0) & (xs <= w - 1) & (ys >= 0) & (ys <= h - 1)
    values = cv2.remap(grey, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
    step = np.abs(np.diff(values, axis=1))
    step[~(ok[:, 1:] & ok[:, :-1])] = 0
    best = step.argmax(axis=1)
    use = step[np.arange(rays), best] > 0
    if use.sum() < 12:
        return rough
    px = (xs[np.arange(rays), best] + xs[np.arange(rays), best + 1])[use] / 2
    py = (ys[np.arange(rays), best] + ys[np.arange(rays), best + 1])[use] / 2
    c = fit_circle(px, py)
    error = np.abs(np.hypot(px - c.x, py - c.y) - c.r)
    keep = error <= np.quantile(error, 0.8)
    return fit_circle(px[keep], py[keep]) if keep.sum() >= 12 else c


def find_dish(rgb: np.ndarray) -> Circle | None:
    """The largest clear circle in the picture, or None. Found on a small copy, then moved onto the edge at full size."""
    h, w = rgb.shape[:2]
    k = 480.0 / max(h, w)
    small = cv2.resize(rgb, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    grey = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), 5)
    short = min(small.shape[:2])
    found = cv2.HoughCircles(grey, cv2.HOUGH_GRADIENT, dp=1.5, minDist=short, param1=120, param2=40,
                             minRadius=int(0.25 * short), maxRadius=int(0.75 * short))
    if found is None:
        return None
    x, y, r = found[0][0]
    return refine(rgb, Circle(float(x / k), float(y / k), float(r / k)))


def background(lab: np.ndarray, region: np.ndarray, sigma: float) -> np.ndarray:
    """The picture blurred inside the region only, so the dark surround does not leak in at the edge.

    The blur reaches about three sigma. A pixel in the middle of something large has no background that near, so
    for those pixels the blur is widened, twice as far each time; the last resort is the median background colour.
    """
    region = region.astype(np.float32)
    out = np.empty(lab.shape, np.float32)
    todo = np.ones(region.shape, bool)
    for step in range(5):
        s = sigma * 2 ** step
        weight = cv2.GaussianBlur(region, (0, 0), s)
        total = cv2.GaussianBlur(lab * region[..., None], (0, 0), s)
        enough = todo & (weight >= 0.02)
        out[enough] = (total / np.maximum(weight, 1e-6)[..., None])[enough]
        todo &= ~enough
        if not todo.any():
            return out
    out[todo] = np.median(lab[region > 0], axis=0) if region.any() else lab[todo].mean(axis=0)
    return out


def robust_cut(values: np.ndarray, spread: float = 3.0) -> float:
    """The median plus `spread` times the scaled median absolute deviation."""
    middle = np.median(values)
    return float(middle + spread * 1.4826 * np.median(np.abs(values - middle)) + 1e-3)


def difference(rgb: np.ndarray, region: np.ndarray, sigma: float) -> np.ndarray:
    """How far each pixel is from the background around it, in CIELAB units.

    The background is learnt only from pixels that look like background. The first guess is the dish's typical
    colour: pixels far from it are left out, whatever their size, so a large colony does not become background. The
    background is then the blur of what is left, which follows uneven light, and one more round leaves out what that
    finds.
    """
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    small = 4 if min(rgb.shape[:2]) >= 800 else 1          # a blurred background does not need full size
    size = (rgb.shape[1] // small, rgb.shape[0] // small)
    lab_s = cv2.resize(lab, size, interpolation=cv2.INTER_AREA) if small > 1 else lab
    reg_s = cv2.resize(region.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool) if small > 1 else region
    if not reg_s.any():
        return np.zeros(rgb.shape[:2], np.float32)
    typical = np.median(lab_s[reg_s], axis=0)
    far = np.linalg.norm(lab_s - typical, axis=2)
    keep = reg_s & (far <= robust_cut(far[reg_s]))
    for _ in range(2):
        if keep.sum() < 0.2 * reg_s.sum():     # mostly things, hardly any background left to learn from
            keep = reg_s
        back = background(lab_s, keep, max(1.0, sigma / small))
        far = np.linalg.norm(lab_s - back, axis=2)
        keep = reg_s & (far <= robust_cut(far[reg_s]))
    if small > 1:
        back = cv2.resize(back, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.linalg.norm(lab - back, axis=2)


def noise(far: np.ndarray, region: np.ndarray) -> float:
    """The spread of the background's own differences: the median absolute deviation, scaled to a standard deviation."""
    inside = far[region]
    return float(1.4826 * np.median(np.abs(inside - np.median(inside)))) if inside.size else 0.0


def cut_necks(mask: np.ndarray, min_distance: int) -> np.ndarray:
    """Touching blobs cut apart. Returns a numbered map, 0 where there is nothing.

    The seeds are the peaks of the distance from the blob's edge, at least `min_distance` apart; every pixel of the
    mask then goes to the nearest seed of its own blob. That cuts two touching discs at their neck. It is meant for
    things of a similar size, which is what grows or crawls in one dish.
    """
    mask = mask.astype(bool)
    count, blobs, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    k = 2 * max(1, min_distance) + 1
    peaks = mask & (distance >= cv2.dilate(distance, np.ones((k, k), np.uint8)) - 1e-6) & (distance >= 0.5 * max(1, min_distance))
    seeds_count, seeds = cv2.connectedComponents(peaks.astype(np.uint8))
    out = np.zeros(mask.shape, np.int32)
    n = 0
    for blob in range(1, count):
        x, y, w, h = stats[blob, :4]                    # each blob is handled inside its own box
        here = blobs[y:y + h, x:x + w] == blob
        local = seeds[y:y + h, x:x + w]
        inside = np.unique(local[here & (local > 0)])
        target = out[y:y + h, x:x + w]
        if len(inside) <= 1:
            n += 1
            target[here] = n
            continue
        # the nearest seed of this blob, found with one distance transform from all of its seeds at once
        free = np.ones(here.shape, np.uint8)
        free[np.isin(local, inside)] = 0
        _, nearest = cv2.distanceTransformWithLabels(free, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
        for i in np.unique(nearest[here]):
            n += 1
            target[here & (nearest == i)] = n
    return out


def things(rgb: np.ndarray, region: np.ndarray, radius: float, settings: Settings = Settings()) -> np.ndarray:
    """The mask of everything inside `region` that is not background. `radius` is the dish radius in pixels."""
    far = difference(rgb, region, settings.blur * radius)
    mask = region & (far >= max(settings.floor, settings.threshold * noise(far, region)))
    k = 2 * max(0, round(settings.open * radius)) + 1
    if k > 1:
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    count, numbered, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < settings.min_area * np.pi * radius ** 2)
    return mask & ~np.isin(numbered, small)


def outline_dish(rgb: np.ndarray, circle: Circle | None, settings: Settings = Settings(), label: str = "thing") -> list[Shape]:
    """Outlines of the things in the dish, in pixels of `rgb`. With no circle, the whole picture is searched."""
    h, w = rgb.shape[:2]
    if settings.work and max(h, w) > settings.work:
        k = settings.work / max(h, w)
        small = cv2.resize(rgb, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
        sx, sy = small.shape[1] / w, small.shape[0] / h
        c = None if circle is None else Circle(circle.x * sx, circle.y * sy, circle.r * min(sx, sy))
        found = outline_dish(small, c, replace(settings, work=0, tolerance=settings.tolerance * k), label)
        return [Shape(s.label, tuple(((x + 0.5) / sx - 0.5, (y + 0.5) / sy - 0.5) for x, y in s.points), s.score, s.source) for s in found]
    if circle is None:
        region, radius = np.ones((h, w), bool), min(h, w) / 2
    else:
        region, radius = circle.mask(h, w, settings.shrink), circle.r
    mask = things(rgb, region, radius, settings)
    if not settings.split:
        out = outlines(mask, label, settings.tolerance)
    else:
        numbered = cut_necks(mask, max(2, round((settings.neck or settings.open * 2) * radius)))
        out = []
        boxes = cv2.connectedComponentsWithStats((numbered > 0).astype(np.uint8), connectivity=8)[2]
        _, blobs = cv2.connectedComponents((numbered > 0).astype(np.uint8), connectivity=8)
        for b in range(1, len(boxes)):
            x, y, bw, bh = boxes[b, :4]
            crop = numbered[y:y + bh, x:x + bw] * (blobs[y:y + bh, x:x + bw] == b)
            for n in np.unique(crop[crop > 0]):
                for s in outlines(crop == n, label, settings.tolerance):
                    out.append(Shape(s.label, tuple((px + x, py + y) for px, py in s.points), s.score, s.source))
    if settings.min_saturation > 0 or settings.hue_low > 0 or settings.hue_high < 180:
        out = by_colour(rgb, out, settings.hue_low, settings.hue_high, settings.min_saturation)
    return out
