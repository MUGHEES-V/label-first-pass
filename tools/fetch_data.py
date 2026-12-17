"""Download the COYL-1 files this repo is tuned and tested on, and check them.

    python tools/fetch_data.py --into data/coyl

The files are the Parquet copy of COYL-1 on Hugging Face (dronefreak/COYL-1-Midge-Larvae, `full` config, original
JPEG bytes), pinned to one commit so the bytes cannot change under the numbers. COYL-1 is by Dandrifosse et al.
(2026), CC BY 4.0, Zenodo record 24393006.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REVISION = "0a833b877c7fbd5ad77c878e2e03ff147fe4d28f"
BASE = f"https://huggingface.co/datasets/dronefreak/COYL-1-Midge-Larvae/resolve/{REVISION}/data/full/"
FILES = {
    "validation-000.parquet": "aefab97a0df5479c0b6791b16bab4378fc92540b1a1a0107da8674615226e2d2",
    "validation-001.parquet": "959967ea29aabe586231ca224d3064e901ffc593ae4b07d7a4ee16e779542e5b",
    "test-000.parquet": "b9e4933cc1e62108b40273c882b14d0de50e8948a1c7072b5be2a139d6987102",
    "test2-000.parquet": "9de434f3122ff112976fb8eb47e015b1f5a2488a454e5eca9c00e240a27828c7",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--into", default="data/coyl")
    args = ap.parse_args()
    folder = Path(args.into)
    folder.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, want in FILES.items():
        path = folder / name
        if not path.exists() or sha256(path) != want:
            print(f"downloading {name}", flush=True)
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(BASE + name, part)
            part.replace(path)
        got = sha256(path)
        print(f"{'ok ' if got == want else 'BAD'} {name} {got}")
        bad += got != want
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
