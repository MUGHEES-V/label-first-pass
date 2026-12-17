"""The pictures in the README, from the held-out run.

    python tools/demo.py --data data/coyl

The photo is picked by a rule, not by eye: of the test photos, the one whose F1 is the median. The crop is the
square with the most larvae in it, drawn at three times the working size. Outlines are coloured by the species the hue names (magenta for the
orange species, cyan for the yellow one), and true boxes the first pass missed are drawn in red. The photos are COYL-1, CC BY 4.0, by
Dandrifosse et al. (2026).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
import _data   # noqa: E402
import _score  # noqa: E402
from firstpass.colour import name_by_hue  # noqa: E402
from firstpass.frozen import CUP, HUE_CUT, SETTINGS  # noqa: E402
from firstpass.review import pair_boxes  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COLOURS = {"orange": (255, 0, 255), "yellow": (255, 255, 0)}      # BGR: magenta and cyan, which no larva is


def f1_of(row: dict) -> float:
    found = row["accepted"] + row["adjusted"]
    p = found / max(1, found + row["deleted"])
    q = found / max(1, found + row["added"])
    return 2 * p * q / (p + q) if p + q else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/coyl")
    ap.add_argument("--side", type=int, default=300, help="the side of each crop, in pixels of the 1280 working copy")
    args = ap.parse_args()
    held = json.loads((ROOT / "results" / "heldout.json").read_text(encoding="utf-8"))
    rows = sorted(held["test"]["per_photo"], key=f1_of)
    pick = rows[len(rows) // 2]
    photo = next(p for p in _data.rows(Path(args.data), "test") if p.name == pick["photo"])
    shapes = name_by_hue(photo.rgb, _score.pipeline(photo.rgb, SETTINGS, CUP), HUE_CUT, "orange", "yellow")
    h, w = photo.rgb.shape[:2]
    k = _data.WORK / max(h, w)
    small = cv2.resize(cv2.cvtColor(photo.rgb, cv2.COLOR_RGB2BGR), (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    z = 3
    big = cv2.resize(small, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)            # drawn at three times the working size
    found = {j for _, j, _ in pair_boxes(_score.box_array(shapes, _score.working_pixel(photo.rgb, SETTINGS.work)), photo.boxes, 0.5)}
    for s in shapes:
        pts = np.rint((np.array(s.points) + 0.5) * k * z - 0.5).astype(np.int32)
        cv2.polylines(big, [pts], True, COLOURS[s.label], 2, cv2.LINE_AA)
    for j, b in enumerate(photo.boxes):
        if j not in found:
            x0, y0, x1, y1 = np.rint(b * k * z).astype(int)
            cv2.rectangle(big, (x0, y0), (x1, y1), (40, 40, 230), 2)
    # the densest square, counted on the true boxes' centres
    side = args.side
    cx = (photo.boxes[:, 0] + photo.boxes[:, 2]) / 2 * k
    cy = (photo.boxes[:, 1] + photo.boxes[:, 3]) / 2 * k
    grid = [(x, y) for y in range(0, small.shape[0] - side + 1, 40) for x in range(0, small.shape[1] - side + 1, 40)]
    count = [int(((cx >= x) & (cx < x + side) & (cy >= y) & (cy < y + side)).sum()) for x, y in grid]
    x, y = grid[int(np.argmax(count))]
    media = ROOT / "media"
    media.mkdir(exist_ok=True)
    cv2.imwrite(str(media / "first_pass.jpg"), big[y * z:(y + side) * z, x * z:(x + side) * z], [cv2.IMWRITE_JPEG_QUALITY, 88])
    whole = small.copy()
    for s in shapes:
        cv2.polylines(whole, [np.rint(np.array(s.points) * k).astype(np.int32)], True, COLOURS[s.label], 1)
    cv2.imwrite(str(media / "whole_photo.jpg"), whole, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"photo {pick['photo']} ({pick['device']}), F1 {f1_of(pick):.3f}, {len(photo.boxes)} larvae, {len(shapes)} outlines; "
          f"crop at {(x, y)} with {max(count)} larvae")
    return 0


if __name__ == "__main__":
    sys.exit(main())
