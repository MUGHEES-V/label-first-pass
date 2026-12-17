"""Choose the dish settings on the tuning photos (COYL-1 validation, 51 photos) and freeze them.

    python tools/tune.py --data data/coyl --store data/small

Every setting in GRID is run on every tuning photo at the working size (1280 pixels on the longer side). The one
with the highest F1 over all larvae is frozen into firstpass/frozen.json; ties go to fewer corrections, then to
the first in the grid's order. The hue cut
between the two species is then chosen on the outlines that setting pairs with a true box. Nothing here reads the
test photos. Every setting's numbers are written to results/tune.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
import _data   # noqa: E402
import _score  # noqa: E402
from firstpass.dish import Settings  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOLERANCE = 1.0          # outline simplification, in pixels of the photo

# The grid, as fixed in PROTOCOL.md before the first tuning run.
COLOUR = {"off": {}, "sat60": dict(hue_low=5.0, hue_high=40.0, min_saturation=60.0),
          "sat100": dict(hue_low=5.0, hue_high=40.0, min_saturation=100.0)}
SPLIT = {"off": dict(split=False), "neck0.02": dict(split=True, neck=0.02), "neck0.03": dict(split=True, neck=0.03)}
GRID = dict(threshold=(4.0, 8.0), floor=(30.0, 45.0, 60.0, 80.0), open=(0.0, 0.001), min_area=(1e-5, 3e-5),
            colour=tuple(COLOUR), split=tuple(SPLIT), cup=("hough", "none"))

PHOTOS = None


def candidates() -> list[dict]:
    keys = list(GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*(GRID[k] for k in keys))]


def settings_of(c: dict) -> Settings:
    return Settings(threshold=c["threshold"], floor=c["floor"], open=c["open"], min_area=c["min_area"],
                    tolerance=TOLERANCE, work=_data.WORK, **COLOUR[c["colour"]], **SPLIT[c["split"]])


def _load(data: str, store: str) -> None:
    global PHOTOS
    PHOTOS = _data.small(Path(data), "tune", Path(store))


def run(c: dict, photos=None) -> dict:
    """One candidate on every tuning photo. The photos are already at the working size, so the outline tolerance
    is scaled to match what the command line does on the full photo."""
    s = settings_of(c)
    total, errors = None, []
    for p in photos or PHOTOS:
        shapes = _score.pipeline(p.rgb, replace(s, work=0, tolerance=TOLERANCE * p.scale), c["cup"])
        r = _score.review(shapes, p.boxes)
        total = r if total is None else total + r
        errors.append(_score.count_error(r))
    return {"candidate": c, "review": total.to_dict(), "f1": round(_score.f1(total), 4),
            "precision": round(total.precision, 4), "recall": round(total.recall, 4),
            "corrections": total.corrections, "median_count_error": round(float(np.median(errors)), 4)}


def hue_cut(c: dict, photos) -> tuple[float, float, int]:
    """The cut that names the most paired outlines right, from 10 to 40 in steps of 0.5. Returns (cut, accuracy, n)."""
    s = settings_of(c)
    pairs = []
    for p in photos:
        shapes = _score.pipeline(p.rgb, replace(s, work=0, tolerance=TOLERANCE * p.scale), c["cup"])
        pairs += _score.hues(p.rgb, shapes, p.boxes, p.kinds)
    h = np.array([x for x, _ in pairs])
    orange = np.array([k == "orange" for _, k in pairs])
    best = max(((float(cut), float(np.mean((h < cut) == orange))) for cut in np.arange(10.0, 40.01, 0.5)), key=lambda t: (t[1], -abs(t[0] - 25)))
    return best[0], best[1], len(pairs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/coyl")
    ap.add_argument("--store", default="data/small")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    _load(args.data, args.store)            # builds the working-size copies once, before the workers start
    todo = candidates()
    print(f"{len(todo)} settings on {len(PHOTOS)} tuning photos, {sum(len(p.boxes) for p in PHOTOS)} larvae", flush=True)
    with Pool(args.workers, initializer=_load, initargs=(args.data, args.store)) as pool:
        results = []
        for i, r in enumerate(pool.imap_unordered(run, todo, chunksize=2), 1):
            results.append(r)
            if i % 48 == 0:
                print(f"  {i} of {len(todo)} done, best F1 so far {max(x['f1'] for x in results):.3f}", flush=True)
    results.sort(key=lambda r: (-r["f1"], r["corrections"], todo.index(r["candidate"])))     # then the grid's own order
    best = results[0]
    cut, accuracy, n = hue_cut(best["candidate"], PHOTOS)
    otsu = None
    for p in PHOTOS:
        r = _score.review(_score.saturation_otsu(p.rgb), p.boxes)
        otsu = r if otsu is None else otsu + r
    out = {"photos": len(PHOTOS), "larvae": int(sum(len(p.boxes) for p in PHOTOS)), "chosen": best,
           "hue_cut": {"cut": cut, "accuracy": round(accuracy, 4), "paired": n},
           "baseline_saturation_otsu": {"review": otsu.to_dict(), "f1": round(_score.f1(otsu), 4)},
           "all": results}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "tune.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    c = best["candidate"]
    frozen = {"chosen_on": "COYL-1 validation split, 51 photos; see PROTOCOL.md and results/tune.json",
              "settings": settings_of(c).to_dict(), "cup": c["cup"], "hue_cut": cut, "kinds": ["orange", "yellow"]}
    (ROOT / "firstpass" / "frozen.json").write_text(json.dumps(frozen, indent=1) + "\n", encoding="utf-8")
    print(f"chosen: {c}\n  F1 {best['f1']}, precision {best['precision']}, recall {best['recall']}, {best['review']}")
    print(f"hue cut {cut}: {accuracy:.3f} of {n} paired outlines named right; saturation baseline F1 {out['baseline_saturation_otsu']['f1']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
