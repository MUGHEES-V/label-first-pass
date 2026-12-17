"""Command line.

    firstpass dish     photos/*.jpg --out labels/            outline the things in each dish: COCO, CVAT and a picture each
    firstpass dish     photos/*.jpg --out labels/ --by-hue orange,yellow     and name each one by its colour
    firstpass propose  photos/*.jpg --ask "face" --model gemma3:12b --rules rules.json --out labels/
    firstpass review   first.xml corrected.xml               how many corrections the first pass left

Exit codes: 0 fine, 1 a picture had no dish, 2 a file or an option could not be read.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import export
from .dish import Circle, find_dish, outline_dish
from .colour import name_by_hue
from .frozen import CUP, HUE_CUT, SETTINGS
from .records import Page
from .review import Review, compare


def load(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)


def overlay(rgb: np.ndarray, page: Page, circle: Circle | None) -> np.ndarray:
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    width = max(1, round(min(rgb.shape[:2]) / 600))
    if circle is not None:
        cv2.circle(out, (round(circle.x), round(circle.y)), round(circle.r * (1 - SETTINGS.shrink)), (255, 200, 0), width)
    cv2.polylines(out, [np.rint(np.array(s.points)).astype(np.int32) for s in page.shapes], True, (0, 230, 255), width)
    for b in page.boxes:
        cv2.rectangle(out, (round(b.x0), round(b.y0)), (round(b.x1), round(b.y1)), (60, 60, 255), width)
    return out


def dish_cmd(args) -> int:
    pages, missing = [], 0
    out = Path(args.out)
    whole = args.no_dish or args.cup == "none"
    kinds = args.by_hue.split(",") if args.by_hue else None
    if kinds is not None and (len(kinds) != 2 or args.hue_cut is None):
        raise ValueError("--by-hue takes two names, such as orange,yellow, and needs a hue cut (frozen.json or --hue-cut)")
    settings = replace(SETTINGS, hue_low=0.0, hue_high=180.0, min_saturation=0.0) if args.any_colour else SETTINGS
    out.mkdir(parents=True, exist_ok=True)
    for path in args.photos:
        rgb = load(path)
        circle = None if whole else find_dish(rgb)
        if circle is None and not whole:
            print(f"{path}: no dish found; use --no-dish to search the whole picture", file=sys.stderr)
            missing += 1
            continue
        shapes = outline_dish(rgb, circle, settings, args.label)
        if kinds is not None:
            shapes = name_by_hue(rgb, shapes, args.hue_cut, kinds[0], kinds[1])
        page = Page(Path(path).name, rgb.shape[1], rgb.shape[0], shapes)
        pages.append(page)
        cv2.imwrite(str(out / f"{Path(path).stem}_outlined.jpg"), overlay(rgb, page, circle), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{path}: {len(page.shapes)} outlined")
    if pages:
        coco, cvat = export.write(pages, out, task=args.task)
        print(f"written: {coco} and {cvat}")
    return 1 if missing else 0


def propose_cmd(args) -> int:
    from .cache import Cached
    from .geometry import outlines
    from .propose import Ollama
    from .rules import apply
    rules = json.loads(Path(args.rules).read_text(encoding="utf-8")) if args.rules else []
    ask = Cached(Ollama(args.model, args.host), args.cache, args.model)
    sam = None
    if args.sam:
        from .refine import Sam
        sam = Sam(args.sam)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pages = []
    for path in args.photos:
        rgb = load(path)
        boxes = [b for question in args.ask for b in ask(rgb, question)]
        kept, dropped = apply(boxes, rules, rgb)
        page = Page(Path(path).name, rgb.shape[1], rgb.shape[0], boxes=kept)
        if sam is not None:
            for b, m in zip(kept, sam(rgb, kept)):
                page.shapes += outlines(m, b.label, 1.0, score=b.score)[:1]
            page.boxes = []
        pages.append(page)
        cv2.imwrite(str(out / f"{Path(path).stem}_proposed.jpg"), overlay(rgb, page, None), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{path}: {len(boxes)} proposed, {len(kept)} kept" + "".join(f"\n  dropped {d.box.label} by {d.rule}: {d.why}" for d in dropped))
    export.write(pages, out, task=args.task)
    print(f"model calls: {ask.calls}, answers from the cache: {ask.hits}")
    return 0


def read_any(path: str) -> list[Page]:
    text = Path(path).read_text(encoding="utf-8")
    return export.from_cvat(text) if text.lstrip().startswith("<") else export.from_coco(json.loads(text))


def review_cmd(args) -> int:
    first = {p.name: p for p in read_any(args.first)}
    truth = {p.name: p for p in read_any(args.truth)}
    total = Review(0, 0, 0, 0)
    for name, t in truth.items():
        f = first.get(name, Page(name, t.width, t.height))
        r = compare(f.shapes, t.shapes, t.height, t.width, args.match, args.accept)
        total = total + r
        print(f"{name}: {r.accepted} accepted, {r.adjusted} adjusted, {r.deleted} deleted, {r.added} added")
    print(f"all {len(truth)} pictures: {total.truth} true outlines; the first pass left {total.corrections} corrections "
          f"({total.adjusted} adjusted, {total.deleted} deleted, {total.added} drawn)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="firstpass", description="A first pass for image labelling.")
    sub = ap.add_subparsers(dest="command", required=True)
    d = sub.add_parser("dish", help="outline the things in a dish with plain image processing")
    d.add_argument("photos", nargs="+")
    d.add_argument("--out", required=True)
    d.add_argument("--label", default="colony")
    d.add_argument("--task", default="first pass")
    d.add_argument("--no-dish", action="store_true", help="search the whole picture, no dish")
    d.add_argument("--cup", choices=("hough", "none"), default=CUP, help=f"find the dish first, or not (frozen: {CUP})")
    d.add_argument("--any-colour", action="store_true",
                   help="turn off the colour gate; the frozen one keeps only saturated orange to yellow things")
    d.add_argument("--by-hue", help="two label names, such as orange,yellow: each outline is named by its median hue")
    d.add_argument("--hue-cut", type=float, default=HUE_CUT, help=f"the hue between the two names, OpenCV 0 to 180 (frozen: {HUE_CUT})")
    d.set_defaults(fn=dish_cmd)
    p = sub.add_parser("propose", help="ask a vision model served by Ollama, then apply rules")
    p.add_argument("photos", nargs="+")
    p.add_argument("--ask", action="append", required=True, help="what to find; give it more than once for more labels")
    p.add_argument("--model", required=True)
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--rules")
    p.add_argument("--sam", help="a Segment Anything checkpoint, to turn boxes into outlines")
    p.add_argument("--cache", default=".firstpass-cache")
    p.add_argument("--out", required=True)
    p.add_argument("--task", default="first pass")
    p.set_defaults(fn=propose_cmd)
    r = sub.add_parser("review", help="count the corrections between a first pass and the corrected file")
    r.add_argument("first")
    r.add_argument("truth")
    r.add_argument("--match", type=float, default=0.5)
    r.add_argument("--accept", type=float, default=0.8)
    r.set_defaults(fn=review_cmd)
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code not in (0, None) else 0
    try:
        return args.fn(args)
    except (OSError, ValueError, KeyError, ImportError) as e:
        print(f"could not run: {e}", file=sys.stderr)
        return 2
