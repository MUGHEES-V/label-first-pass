"""The one held-out run: the frozen first pass on COYL-1 test (26 photos) and test2 (40 photos, taken in 2026 in
other rooms and with other phones).

    python tools/evaluate.py --data data/coyl --store data/small

It refuses to run when results/heldout.json exists: the test photos are used once. The frozen first pass runs the
way the command line runs it, on the full photo; the baseline and the two ablations run on the working-size copies.
Before the test photos are opened, the full-photo path is checked against the working-size path on the tuning
photos, so the tuning numbers are known to describe what the command line does.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
import _data   # noqa: E402
import _score  # noqa: E402
from firstpass.dish import Settings  # noqa: E402
from firstpass.frozen import CUP, HUE_CUT, SETTINGS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "heldout.json"


def summary(total, errors, right=0, paired=0) -> dict:
    d = {"review": total.to_dict(), "truth": total.truth, "first_pass": total.first_pass, "corrections": total.corrections,
         "f1": round(_score.f1(total), 4), "precision": round(total.precision, 4), "recall": round(total.recall, 4),
         "median_count_error": round(float(np.median(errors)), 4), "photos": len(errors)}
    if paired:
        d["named_right"], d["paired"], d["naming_accuracy"] = right, paired, round(right / paired, 4)
    return d


def full_path(folder: Path, split: str) -> tuple[dict, dict, list[dict]]:
    """The frozen first pass on the full photos, as the command line runs it; per device as well."""
    totals, per_photo, seconds = {}, [], []
    for p in _data.rows(folder, split):
        t = time.perf_counter()
        shapes = _score.pipeline(p.rgb, SETTINGS, CUP)
        seconds.append(time.perf_counter() - t)
        pixel = _score.working_pixel(p.rgb, SETTINGS.work)
        r = _score.review(shapes, p.boxes, pixel)
        right, paired = _score.naming(p.rgb, shapes, p.boxes, p.kinds, HUE_CUT, pixel)
        per_photo.append({"photo": p.name, "device": p.device, **r.to_dict(), "named_right": right, "paired": paired,
                          "count_error": round(_score.count_error(r), 4), "seconds": round(seconds[-1], 3)})
        for key in ("all", p.device):
            t0, e0, n0, q0 = totals.get(key, (None, [], 0, 0))
            totals[key] = (r if t0 is None else t0 + r, e0 + [_score.count_error(r)], n0 + right, q0 + paired)
    out = {k: summary(*v) for k, v in totals.items()}
    return out, {"median_seconds": round(float(np.median(seconds)), 3), "max_seconds": round(float(np.max(seconds)), 3)}, per_photo


def working(photos, run) -> dict:
    total, errors = None, []
    for p in photos:
        r = _score.review(run(p), p.boxes)
        total = r if total is None else total + r
        errors.append(_score.count_error(r))
    return summary(total, errors)


def at_work(settings: Settings, cup):
    return lambda p: _score.pipeline(p.rgb, replace(settings, work=0, tolerance=settings.tolerance * p.scale), cup)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/coyl")
    ap.add_argument("--store", default="data/small")
    args = ap.parse_args()
    if OUT.exists():
        print(f"{OUT.name} exists: the held-out run has been made and is not made again.", file=sys.stderr)
        return 1
    if HUE_CUT is None or not (ROOT / "firstpass" / "frozen.json").exists():
        print("no frozen settings: run tools/tune.py first", file=sys.stderr)
        return 1
    folder, store = Path(args.data), Path(args.store)

    # 1. on the tuning photos only: does the full-photo path give what tuning measured?
    tune_full, _, _ = full_path(folder, "tune")
    tune_work = working(_data.small(folder, "tune", store), at_work(SETTINGS, CUP))
    print(f"tuning photos, full path F1 {tune_full['all']['f1']}, working-size path F1 {tune_work['f1']}", flush=True)

    # 2. the held-out run
    other_cup = "none" if CUP == "hough" else "hough"
    no_colour = replace(SETTINGS, hue_low=0.0, hue_high=180.0, min_saturation=0.0)
    result = {"frozen": {"settings": SETTINGS.to_dict(), "cup": CUP, "hue_cut": HUE_CUT},
              "tuning_check": {"full_path": tune_full["all"], "working_size_path": tune_work}}
    for split in ("test", "test2"):
        frozen, timing, per_photo = full_path(folder, split)
        small = _data.small(folder, split, store)
        result[split] = {
            "frozen": frozen, "timing": timing, "per_photo": per_photo,
            "baseline_saturation_otsu": working(small, lambda p: _score.saturation_otsu(p.rgb)),
            f"ablation_cup_{other_cup}": working(small, at_work(SETTINGS, other_cup)),
            "ablation_no_colour_gate": working(small, at_work(no_colour, CUP)),
        }
        print(f"{split}: frozen F1 {frozen['all']['f1']}, baseline F1 {result[split]['baseline_saturation_otsu']['f1']}", flush=True)
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"written {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
