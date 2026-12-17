"""What a first pass produces: labelled shapes on a picture."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Box:
    label: str
    x0: float
    y0: float
    x1: float
    y1: float
    score: float = 1.0

    def __post_init__(self):
        if not (self.x1 > self.x0 and self.y1 > self.y0):
            raise ValueError(f"a box needs x1 > x0 and y1 > y0, got {self.x0}, {self.y0}, {self.x1}, {self.y1}")

    @property
    def area(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0)

    def to_dict(self) -> dict:
        return {"label": self.label, "box": [self.x0, self.y0, self.x1, self.y1], "score": self.score}

    @staticmethod
    def from_dict(d: dict) -> "Box":
        return Box(d["label"], *map(float, d["box"]), float(d.get("score", 1.0)))


@dataclass(frozen=True)
class Shape:
    """One outlined thing. `points` is the outer ring, (x, y) in pixels, at least three of them."""
    label: str
    points: tuple[tuple[float, float], ...]
    score: float = 1.0
    source: str = "auto"

    def __post_init__(self):
        if len(self.points) < 3:
            raise ValueError("an outline needs at least three points")

    @property
    def box(self) -> tuple[float, float, float, float]:
        xs, ys = [p[0] for p in self.points], [p[1] for p in self.points]
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def area(self) -> float:
        """The shoelace formula."""
        p = self.points
        return abs(sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))) / 2.0


@dataclass
class Page:
    """One picture and what was found in it."""
    name: str
    width: int
    height: int
    shapes: list[Shape] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
