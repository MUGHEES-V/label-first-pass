"""The short clip at the top of the README, drawn from the first pass on the test photo of the README pictures.

    python tools/clip.py --data data/coyl --out media/clip.gif --mp4 clip.mp4

It uses the one test photo of tools/demo.py, picked by the same rule (the median F1 of the test photos, from
results/heldout.json), with the same frozen settings, and nothing else. First the whole photo at working size, then the
first pass's outlines fading in, magenta for the orange species and cyan for the yellow one. Then a hard cut to the crop
of media/first_pass.jpg (the square with the most larvae, chosen by demo.py's rule) with the same outlines, where the
red boxes of the larvae that the first pass missed fade in. Every outline and box is the pipeline's own output or the
dataset's own box. The pace is set for reading, not the speed of the tool. Needs Pillow and ffmpeg, which the package
does not.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.append(str(Path(__file__).resolve().parent))
import _data   # noqa: E402
import _score  # noqa: E402
from demo import COLOURS, f1_of  # noqa: E402
from firstpass.colour import name_by_hue  # noqa: E402
from firstpass.frozen import CUP, HUE_CUT, SETTINGS  # noqa: E402
from firstpass.review import pair_boxes  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CREDIT = "Photo: COYL-1, Dandrifosse et al. 2026, CC BY 4.0"
# (start, end, caption) in seconds. Scene A (the whole photo) runs until CUT, scene B (the crop) after it.
CAPTIONS = [(0.0, 1.0, "A photo of midge larvae in a dish"),
            (1.0, 3.4, "Every larva outlined and named by colour"),
            (3.4, 5.4, "Magenta: orange species. Cyan: yellow one"),
            (5.4, 9.0, "Red: larvae it missed, mostly touching")]
CUT, END = 3.4, 9.0
OUTLINES_AT, MISSED_AT = 1.1, 5.5
FADE = 0.5
DARK = (24, 20, 17)  # BGR
RED = (40, 40, 230)


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def ramp(t: float, start: float, length: float = FADE) -> float:
    return ease((t - start) / length)


def blend(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    return a if alpha <= 0 else b if alpha >= 1 else cv2.addWeighted(a, 1 - alpha, b, alpha, 0)


def pictures(args) -> dict:
    """The photo, its outlines and the missed boxes, as demo.py makes them. Returns the two crops' source images."""
    held = json.loads((ROOT / "results" / "heldout.json").read_text(encoding="utf-8"))
    rows = sorted(held["test"]["per_photo"], key=f1_of)
    pick = rows[len(rows) // 2]
    photo = next(p for p in _data.rows(Path(args.data), "test") if p.name == pick["photo"])
    shapes = name_by_hue(photo.rgb, _score.pipeline(photo.rgb, SETTINGS, CUP), HUE_CUT, "orange", "yellow")
    h, w = photo.rgb.shape[:2]
    k = _data.WORK / max(h, w)
    small = cv2.resize(cv2.cvtColor(photo.rgb, cv2.COLOR_RGB2BGR), (round(w * k), round(h * k)),
                       interpolation=cv2.INTER_AREA)
    z = 3
    big = cv2.resize(small, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    found = {j for _, j, _ in pair_boxes(_score.box_array(shapes, _score.working_pixel(photo.rgb, SETTINGS.work)),
                                         photo.boxes, 0.5)}
    for s in shapes:
        pts = np.rint((np.array(s.points) + 0.5) * k * z - 0.5).astype(np.int32)
        cv2.polylines(big, [pts], True, COLOURS[s.label], 2, cv2.LINE_AA)
    cx = (photo.boxes[:, 0] + photo.boxes[:, 2]) / 2 * k
    cy = (photo.boxes[:, 1] + photo.boxes[:, 3]) / 2 * k
    side = 300
    grid = [(x, y) for y in range(0, small.shape[0] - side + 1, 40) for x in range(0, small.shape[1] - side + 1, 40)]
    count = [int(((cx >= x) & (cx < x + side) & (cy >= y) & (cy < y + side)).sum()) for x, y in grid]
    x, y = grid[int(np.argmax(count))]
    crop = big[y * z:(y + side) * z, x * z:(x + side) * z].copy()
    crop_red = crop.copy()
    for j, b in enumerate(photo.boxes):
        if j not in found:
            x0, y0, x1, y1 = np.rint(b * k * z).astype(int)
            cv2.rectangle(crop_red, (x0 - x * z, y0 - y * z), (x1 - x * z, y1 - y * z), RED, 2)
    print(f"photo {pick['photo']}, {len(photo.boxes)} larvae, {len(shapes)} outlines, "
          f"{len(photo.boxes) - len(found)} missed, crop at {(x, y)}")
    return {"small": small, "shapes": shapes, "k": k, "crop": crop, "crop_red": crop_red}


def scenes_for(src: dict, width: int, area: int) -> list:
    """Each scene as a pair of pictures of the same size, without and with the layer that fades in."""
    small = src["small"]
    ks = area / small.shape[0]
    plain = cv2.resize(small, (round(small.shape[1] * ks), area), interpolation=cv2.INTER_AREA)
    marked = plain.copy()
    for s in src["shapes"]:
        cv2.polylines(marked, [np.rint(np.array(s.points) * src["k"] * ks).astype(np.int32)], True, COLOURS[s.label], 1,
                      cv2.LINE_AA)
    side = (area, area)
    return [(plain, marked), (cv2.resize(src["crop"], side, interpolation=cv2.INTER_AREA),
                              cv2.resize(src["crop_red"], side, interpolation=cv2.INTER_AREA))]


def frame_at(t, scenes, width, height, area, fonts):
    s = width / 800
    if t < CUT:
        base, top = scenes[0]
        img = blend(base, top, ramp(t, OUTLINES_AT))
    else:
        base, top = scenes[1]
        img = blend(base, top, ramp(t, MISSED_AT))
    out = np.zeros((height, width, 3), np.uint8)
    out[:] = DARK
    left = (width - img.shape[1]) // 2
    out[:area, left:left + img.shape[1]] = img
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).convert("RGBA")
    text = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(text)
    mid = area + (height - area) / 2
    for start, end, caption in CAPTIONS:
        alpha = min(ramp(t, start, 0.2), 1 - ramp(t, end - 0.2, 0.2)) if end < END else ramp(t, start, 0.2)
        if alpha > 0:
            draw.text((round(18 * s), mid), caption, font=fonts[0], fill=(242, 242, 242, round(255 * alpha)),
                      anchor="lm")
    draw.text((width - round(14 * s), mid), CREDIT, font=fonts[1], fill=(150, 156, 163, 255), anchor="rm")
    pil.alpha_composite(text)
    return cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


def render(src, width, fps, folder: Path):
    area = round(width * 3 / 4)
    scenes = scenes_for(src, width, area)
    height = area + round(58 * width / 800)
    height += height % 2
    fonts = (ImageFont.load_default(size=round(21 * width / 800)), ImageFont.load_default(size=round(12 * width / 800)))
    n = round(END * fps)
    for i in range(n):
        cv2.imwrite(str(folder / f"{i:04d}.png"), frame_at(i / fps, scenes, width, height, area, fonts))
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/coyl")
    ap.add_argument("--out", required=True, help="the GIF")
    ap.add_argument("--mp4", help="also write an MP4 at 1280 pixels wide")
    args = ap.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is not on the PATH")
    src = pictures(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        n = render(src, 800, 12, Path(tmp))
        subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", "12", "-i", str(Path(tmp) / "%04d.png"), "-vf",
                        "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
                        ":diff_mode=rectangle", "-loop", "0", str(out)], check=True)
        print(out, out.stat().st_size, "bytes,", n, "frames")
    if args.mp4:
        with tempfile.TemporaryDirectory() as tmp:
            n = render(src, 1280, 24, Path(tmp))
            subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", "24", "-i", str(Path(tmp) / "%04d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "slow", "-movflags",
                            "+faststart", "-an", args.mp4], check=True)
            print(args.mp4, Path(args.mp4).stat().st_size, "bytes,", n, "frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
