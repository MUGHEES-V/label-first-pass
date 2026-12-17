"""Print the README's tables from the result files, so no number in the README is typed by hand.

    python tools/tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results"


def load(name: str):
    path = ROOT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def row(name: str, d: dict) -> str:
    r = d["review"]
    truth = r["accepted"] + r["adjusted"] + r["added"]
    corrections = r["adjusted"] + r["deleted"] + r["added"]
    error = d["median_count_error"]
    error = f"{error:.1%}" if error == error else "not measured"        # NaN is not equal to itself
    return (f"| {name} | {d['f1']:.3f} | {d['precision']:.3f} | {d['recall']:.3f} | {r['accepted']:,} | {r['adjusted']:,} | "
            f"{r['deleted']:,} | {r['added']:,} | {corrections:,} of {truth:,} ({corrections / truth:.0%}) | {error} |")


HEAD = ("| | F1 | Precision | Recall | Accepted | Adjusted | Deleted | Drawn | Corrections | Median count error |\n"
        "|---|---|---|---|---|---|---|---|---|---|")


def main() -> None:
    tune, held, vlm = load("tune.json"), load("heldout.json"), load("vlm.json")
    if tune:
        c = tune["chosen"]
        print(f"Tuning: {tune['photos']} photos, {tune['larvae']:,} larvae, {len(tune['all'])} settings.\n")
        print("Chosen:", ", ".join(f"{k} {v}" for k, v in c["candidate"].items()))
        print(f"\nHue cut {tune['hue_cut']['cut']}: {tune['hue_cut']['accuracy']:.1%} of {tune['hue_cut']['paired']:,} paired outlines named right.\n")
        print(HEAD)
        print(row("Frozen setting", c))
        b = tune["baseline_saturation_otsu"]
        r = b["review"]
        p = (r["accepted"] + r["adjusted"]) / max(1, r["accepted"] + r["adjusted"] + r["deleted"])
        q = (r["accepted"] + r["adjusted"]) / max(1, r["accepted"] + r["adjusted"] + r["added"])
        print(row("Saturation baseline", {"review": r, "f1": b["f1"], "precision": p, "recall": q, "median_count_error": float("nan")}))
        best = {}
        for x in tune["all"]:
            for key in ("cup", "colour", "split"):
                k = (key, x["candidate"][key])
                if k not in best or x["f1"] > best[k]["f1"]:
                    best[k] = x
        print("\nBest F1 on the tuning photos with one choice held fixed:\n\n| Choice | Best F1 |\n|---|---|")
        for (key, value), x in sorted(best.items()):
            print(f"| {key} = {value} | {x['f1']:.3f} |")
    if held:
        print(f"\nCheck on the tuning photos: full-photo path F1 {held['tuning_check']['full_path']['f1']:.3f}, "
              f"working-size path F1 {held['tuning_check']['working_size_path']['f1']:.3f}.")
        for split in ("test", "test2"):
            s = held[split]
            a = s["frozen"]["all"]
            print(f"\n{split}: {a['photos']} photos, {a['truth']:,} larvae. Species by hue: {a['named_right']:,} of {a['paired']:,} "
                  f"paired outlines ({a['naming_accuracy']:.1%}). Seconds per photo on the processor, full photo: "
                  f"median {s['timing']['median_seconds']}, most {s['timing']['max_seconds']}.\n")
            print(HEAD)
            print(row("Frozen first pass", a))
            for key in s:
                if key.startswith(("baseline", "ablation")):
                    print(row(key.replace("_", " "), s[key]))
            devices = [k for k in s["frozen"] if k != "all"]
            if len(devices) > 1:
                print("\n| Phone | Photos | Larvae | F1 | Corrections |\n|---|---|---|---|---|")
                for k in sorted(devices):
                    d = s["frozen"][k]
                    print(f"| {k} | {d['photos']} | {d['truth']:,} | {d['f1']:.3f} | {d['corrections'] / d['truth']:.0%} |")
    if vlm:
        print(f"\nVision model ({vlm['model']}), seven tuning photos:\n\n| Photo | Larvae | Boxes given | F1 | Seconds |\n|---|---|---|---|---|")
        for p in vlm["photos"]:
            print(f"| {p['photo']} | {p['larvae']} | {p['proposed']} | {p['f1']:.3f} | {p['seconds']} |")
        a = vlm["all"]
        print(f"\nAll seven: F1 {a['f1']:.3f}, precision {a['precision']:.3f}, recall {a['recall']:.3f}.")


if __name__ == "__main__":
    main()
