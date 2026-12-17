"""Break the code on purpose, one line at a time, and check that the tests notice.

Each mutant is a small wrong edit to a copy of the package. The test suite is run against that copy. A mutant
is caught when at least one test fails. A mutant that survives is a hole in the tests.

    python tools/mutants.py            # exit code 0 when every mutant is caught
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (file, text to find, text to put in its place, what the mistake is)
MUTANTS = [
    ("records.py", "return abs(sum(", "return (sum(", "the area of an outline can come out negative"),
    ("records.py", "if not (self.x1 > self.x0 and self.y1 > self.y0):", "if False:", "a box with no size is let through"),
    ("geometry.py", "cv2.RETR_EXTERNAL", "cv2.RETR_LIST", "holes come back as outlines of their own"),
    ("geometry.py", "c = cv2.approxPolyDP(c, tolerance, True)", "c = cv2.approxPolyDP(c, tolerance * 5, True)", "outlines stray further than the tolerance"),
    ("geometry.py", "return max(0.0, w) * max(0.0, h) / area", "return w * h / area", "boxes that do not touch count as overlapping"),
    ("cache.py", "h.update(f\"{rgb.shape}|{rgb.dtype}|{prompt}|{model}|\".encode(\"utf-8\"))",
     "h.update(f\"{rgb.shape}|{rgb.dtype}|{model}|\".encode(\"utf-8\"))", "two questions about one picture share an answer"),
    ("cache.py", "self.calls += 1", "pass", "model calls are not counted"),
    ("cache.py", "if self.proposer is None:", "if False:", "an empty cache with no model fails obscurely"),
    ("rules.py", "why = _check(rule, box, everything, rgb)", "why = _check(rule, box, list(boxes), rgb)",
     "parents dropped by an earlier rule still count"),
    ("rules.py", "return None if box.area >= rule[\"pixels\"]", "return None if box.area > rule[\"pixels\"]", "a box exactly at the size limit is dropped"),
    ("rules.py", "if rule.get(\"label\") in (None, box.label)", "if True", "a rule for one label is applied to every label"),
    ("rules.py", "(ycrcb[..., 1] >= 135)", "(ycrcb[..., 1] >= 100)", "the skin test lets blue through"),
    ("propose.py", "x0, x1 = sorted((x0 / scale * width, x1 / scale * width))", "x0, x1 = x0 / scale * width, x1 / scale * width",
     "swapped corners are not put right"),
    ("propose.py", "x1, y1 = max(0.0, x0), max(0.0, y0), min(float(width), x1), min(float(height), y1)",
     "x1, y1 = x0, y0, x1, y1", "boxes that run off the picture are not cut"),
    ("propose.py", "y0, y1 = sorted((y0 / scale * height, y1 / scale * height))", "y0, y1 = sorted((y0 / scale * width, y1 / scale * width))",
     "heights are scaled by the width"),
    ("export.py", "\"bbox\": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)]",
     "\"bbox\": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]", "COCO boxes are written as corners, not as size"),
    ("export.py", "ids = {name: n for n, name in enumerate(labels, start=1)}", "ids = {name: n for n, name in enumerate(labels)}",
     "COCO category numbers start at 0"),
    ("export.py", "tuple(zip(ring[0::2], ring[1::2]))", "tuple(zip(ring[1::2], ring[0::2]))", "COCO outlines are read with x and y swapped"),
    ("export.py", "sorted(root.iter(\"image\"), key=lambda e: int(e.get(\"id\", 0)))", "root.iter(\"image\")", "CVAT images are read in file order"),
    ("export.py", "points=\";\".join(f\"{x:.2f},{y:.2f}\" for x, y in s.points))", "points=\";\".join(f\"{y:.2f},{x:.2f}\" for x, y in s.points))",
     "CVAT points are written with x and y swapped"),
    ("review.py", "if a[i] in used_a or b[i] in used_b:", "if False:", "one true shape can take two partners"),
    ("review.py", "accepted = sum(1 for _, _, o in pairs if o >= accept)\n    n_first", "accepted = sum(1 for _, _, o in pairs if o > accept)\n    n_first",
     "a pair exactly at the accept line is called adjusted"),
    ("review.py", "if overlap[i] < match:", "if overlap[i] < 0:", "shapes that hardly overlap are paired"),
    ("review.py", "for i in np.argsort(-overlap, kind=\"stable\"):", "for i in range(len(overlap)):", "pairs are not taken best first"),
    ("dish.py", "region, radius = circle.mask(h, w, settings.shrink), circle.r", "region, radius = circle.mask(h, w, 0.0), circle.r",
     "the rim is not cut away"),
    ("dish.py", "keep = error <= np.quantile(error, 0.8)", "keep = error >= 0", "glints on the edge pull the circle"),
    ("dish.py", "return refine(rgb, Circle(float(x / k), float(y / k), float(r / k)))", "return Circle(float(x / k), float(y / k), float(r / k))",
     "the circle is not moved onto the edge"),
    ("dish.py", "mask = region & (far >= max(settings.floor, settings.threshold * noise(far, region)))",
     "mask = region & (far >= settings.threshold * noise(far, region))", "with a quiet background every speck becomes a thing"),
    ("dish.py", "small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < settings.min_area * np.pi * radius ** 2)",
     "small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < 0)", "tiny blobs are kept"),
    ("dish.py", "weight = cv2.GaussianBlur(region, (0, 0), s)", "weight = np.ones(region.shape, np.float32)",
     "the dark surround leaks into the background at the edge"),
    ("dish.py", "if not settings.split:", "if settings.split:", "touching things are cut apart when they should not be"),
    ("dish.py", "if len(inside) <= 1:", "if True:", "touching blobs are never cut apart"),
    ("dish.py", "return (xx - self.x) ** 2 + (yy - self.y) ** 2 <= (self.r * (1.0 - shrink)) ** 2",
     "return (xx - self.y) ** 2 + (yy - self.x) ** 2 <= (self.r * (1.0 - shrink)) ** 2", "the circle's x and y are swapped"),
    ("dish.py", "(settings.neck or settings.open * 2)", "(settings.open * 2)", "the seed spacing setting is ignored"),
    ("dish.py", "out.append(Shape(s.label, tuple((px + x, py + y) for px, py in s.points), s.score, s.source))", "out.append(s)",
     "pieces cut apart lose their place in the picture"),
    ("dish.py", "if settings.min_saturation > 0 or settings.hue_low > 0 or settings.hue_high < 180:", "if False:",
     "the colour gate is never applied"),
    ("colour.py", "if hue_low <= h <= hue_high and sat >= min_saturation:", "if hue_low <= h <= hue_high:",
     "grey paper passes the colour gate"),
    ("colour.py", "out.append(Shape(below if h < cut else above, s.points, s.score, s.source))",
     "out.append(Shape(above if h < cut else below, s.points, s.score, s.source))", "the two names are swapped"),
    ("cli.py", "shapes = name_by_hue(rgb, shapes, args.hue_cut, kinds[0], kinds[1])", "pass", "outlines are not named by hue"),
    ("cli.py", "whole = args.no_dish or args.cup == \"none\"", "whole = args.no_dish", "the frozen choice of no cup is ignored"),
    ("cli.py", "if args.any_colour else SETTINGS", "if False else SETTINGS", "the colour gate cannot be turned off"),
    ("cli.py", "return 1 if missing else 0", "return 0", "a picture with no dish looks like success"),
    ("cli.py", "ImageOps.exif_transpose(im)", "im", "a photo stored on its side stays there"),
    ("cli.py", "return 2 if e.code not in (0, None) else 0", "return 0", "a bad command line looks like success"),
]


def run_tests(package_parent: Path) -> bool:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(package_parent), str(ROOT / "tests"), str(ROOT / "tools")])
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(ROOT / "tests"),
                           "--rootdir", str(package_parent), "-c", os.devnull],
                          cwd=package_parent, env=env, capture_output=True, text=True)
    return done.returncode == 0


def main() -> int:
    survivors = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clean = tmp / "clean"
        shutil.copytree(ROOT / "firstpass", clean / "firstpass", ignore=shutil.ignore_patterns("__pycache__"))
        if not run_tests(clean):
            print("the tests fail on the unbroken copy; nothing can be concluded")
            return 2
        for n, (name, find, put, what) in enumerate(MUTANTS, start=1):
            work = tmp / f"m{n}"
            shutil.copytree(clean / "firstpass", work / "firstpass", ignore=shutil.ignore_patterns("__pycache__"))
            path = work / "firstpass" / name
            text = path.read_text(encoding="utf-8")
            if text.count(find) != 1:
                print(f"{n:2d}. NOT APPLIED ({name}): the text to change was found {text.count(find)} times: {what}")
                survivors.append(what)
                continue
            path.write_text(text.replace(find, put), encoding="utf-8")
            caught = not run_tests(work)
            print(f"{n:2d}. {'caught  ' if caught else 'SURVIVED'} {name}: {what}", flush=True)
            if not caught:
                survivors.append(what)
    print(f"{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
