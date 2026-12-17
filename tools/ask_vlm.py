"""A vision model asked for every larva, on seven tuning photos: the five with the fewest larvae and the two with
the most. Scored like the first pass. The answers are cached in results/vlm-cache, so this runs again without the
model and gives the same numbers.

    python tools/ask_vlm.py --data data/coyl --store data/small [--model gemma3:12b]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
import _data   # noqa: E402
import _score  # noqa: E402
from firstpass.cache import Cached  # noqa: E402
from firstpass.propose import Ollama  # noqa: E402
from firstpass.review import compare_boxes  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROMPT = "larva (a small orange or yellow grub)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/coyl")
    ap.add_argument("--store", default="data/small")
    ap.add_argument("--model", default="gemma3:12b")
    ap.add_argument("--offline", action="store_true", help="use only the cached answers, and print without writing results/vlm.json")
    args = ap.parse_args()
    photos = sorted(_data.small(Path(args.data), "tune", Path(args.store)), key=lambda p: (len(p.boxes), p.name))
    chosen = photos[:5] + photos[-2:]
    model = None if args.offline else Ollama(args.model, timeout=3600, options={"num_gpu": 0, "num_predict": 4096})
    ask = Cached(model, ROOT / "results" / "vlm-cache", args.model)
    rows, total = [], None
    for p in chosen:
        t = time.perf_counter()
        boxes = ask(p.rgb, PROMPT)
        seconds = time.perf_counter() - t
        # these are boxes, not pixel outlines, so they are compared as they are, without the one-pixel widening
        first = np.array([[b.x0, b.y0, b.x1, b.y1] for b in boxes]).reshape(-1, 4)
        r = compare_boxes(first, p.boxes, 0.5, 0.75)
        total = r if total is None else total + r
        rows.append({"photo": p.name, "larvae": len(p.boxes), "proposed": len(boxes), **r.to_dict(), "f1": round(_score.f1(r), 4),
                     "seconds": round(seconds, 1)})
        print(rows[-1], flush=True)
    out = {"model": args.model, "prompt": PROMPT, "photos": rows, "all": {**total.to_dict(), "f1": round(_score.f1(total), 4),
           "precision": round(total.precision, 4), "recall": round(total.recall, 4)},
           "model_calls": ask.calls, "from_cache": ask.hits}
    if not args.offline:            # an offline run checks the numbers and leaves the recorded timings alone
        (ROOT / "results" / "vlm.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out["all"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
