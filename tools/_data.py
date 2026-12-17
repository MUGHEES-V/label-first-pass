"""Reading COYL-1: phone photos of a glass cup with midge larvae, and a box for every larva.

The files are the Parquet copy on Hugging Face (`full` config: the original JPEG bytes). Boxes are in the photo as
displayed, that is after its EXIF rotation, so the photo is turned the same way before anything else.
"""
from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.append(str(Path(__file__).resolve().parent.parent))      # last, so that an installed or copied package wins

SPLITS = {"tune": ("validation-000", "validation-001"), "test": ("test-000",), "test2": ("test2-000",)}
# the ClassLabel order in the files: 0 is Sitodiplosis mosellana (orange), 1 is Contarinia tritici (yellow)
KINDS = ("orange", "yellow")


@dataclass
class Photo:
    name: str
    rgb: np.ndarray
    boxes: np.ndarray        # (n, 4) x0, y0, x1, y1 in pixels of the displayed photo
    kinds: list[str]         # "orange" or "yellow" for each box
    device: str
    scale: float = 1.0       # the working copy's size over the photo's; 1.0 for the photo itself


def rows(folder: Path, split: str):
    """The photos of one split, one at a time: they are large."""
    import pyarrow.parquet as pq
    for stem in SPLITS[split]:
        table = pq.ParquetFile(Path(folder) / f"{stem}.parquet")
        for batch in table.iter_batches(batch_size=4, columns=["image", "objects", "file", "width", "height", "device_model"]):
            for r in batch.to_pylist():
                with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
                    rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
                if rgb.shape[:2] != (r["height"], r["width"]):
                    raise ValueError(f"{r['file']}: the turned photo is {rgb.shape[1]} x {rgb.shape[0]}, the record says {r['width']} x {r['height']}")
                objects = r["objects"]
                xywh = np.array(objects["bbox"] if isinstance(objects, dict) else [o["bbox"] for o in objects], np.float64).reshape(-1, 4)
                kinds = objects["category"] if isinstance(objects, dict) else [o["category"] for o in objects]
                boxes = np.column_stack([xywh[:, 0], xywh[:, 1], xywh[:, 0] + xywh[:, 2], xywh[:, 1] + xywh[:, 3]])
                yield Photo(Path(r["file"]).name, rgb, boxes, [KINDS[int(k)] for k in kinds], r["device_model"])


WORK = 1280      # the longer side the pipeline works at; the truth boxes are scaled the same way


def small(folder: Path, split: str, store: Path) -> list[Photo]:
    """The photos of a split at the working size, read once and kept in `store` (one .npz per photo)."""
    import cv2
    store = Path(store) / split
    store.mkdir(parents=True, exist_ok=True)
    done = sorted(store.glob("*.npz"))
    if not (store / "complete").exists():
        for p in rows(folder, split):
            h, w = p.rgb.shape[:2]
            k = WORK / max(h, w)
            rgb = cv2.resize(p.rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
            sx, sy = rgb.shape[1] / w, rgb.shape[0] / h
            boxes = p.boxes * [sx, sy, sx, sy]
            np.savez(store / f"{Path(p.name).stem}.npz", rgb=rgb, boxes=boxes, kinds=np.array(p.kinds), device=p.device, scale=k)
        (store / "complete").write_text("ok")
        done = sorted(store.glob("*.npz"))
    out = []
    for f in done:
        z = np.load(f)
        out.append(Photo(f.stem, z["rgb"], z["boxes"], [str(k) for k in z["kinds"]], str(z["device"]), float(z["scale"])))
    return out
