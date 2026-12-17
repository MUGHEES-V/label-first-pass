"""Writing and reading the two formats a labelling team asks for: COCO JSON and CVAT's XML ("CVAT for images 1.1").

Reading matters as much as writing. The first pass goes into CVAT, a person corrects it, and the corrected file
comes back. Reading it lets the two be compared, which says how much work the first pass really saved (review.py).
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from .records import Box, Page, Shape


def labels_of(pages: list[Page]) -> list[str]:
    return sorted({s.label for p in pages for s in p.shapes} | {b.label for p in pages for b in p.boxes})


# ---------- COCO ----------

def to_coco(pages: list[Page], labels: list[str] | None = None) -> dict:
    labels = labels or labels_of(pages)
    ids = {name: n for n, name in enumerate(labels, start=1)}
    images, annotations = [], []
    for image_id, page in enumerate(pages, start=1):
        images.append({"id": image_id, "file_name": page.name, "width": page.width, "height": page.height})
        for s in page.shapes:
            x0, y0, x1, y1 = s.box
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": ids[s.label], "iscrowd": 0,
                                "segmentation": [[round(v, 2) for p in s.points for v in p]], "area": round(s.area, 2),
                                "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)], "score": round(s.score, 4)})
        for b in page.boxes:
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": ids[b.label], "iscrowd": 0, "segmentation": [],
                                "area": round(b.area, 2), "bbox": [round(b.x0, 2), round(b.y0, 2), round(b.x1 - b.x0, 2), round(b.y1 - b.y0, 2)],
                                "score": round(b.score, 4)})
    return {"images": images, "annotations": annotations, "categories": [{"id": n, "name": name} for name, n in ids.items()]}


def from_coco(data: dict) -> list[Page]:
    names = {c["id"]: c["name"] for c in data["categories"]}
    pages = {i["id"]: Page(i["file_name"], int(i["width"]), int(i["height"])) for i in data["images"]}
    for a in data["annotations"]:
        page, label, score = pages[a["image_id"]], names[a["category_id"]], float(a.get("score", 1.0))
        rings = a.get("segmentation") or []
        if isinstance(rings, dict):
            raise ValueError("run-length masks are not read here, only outlines")
        for ring in rings:
            page.shapes.append(Shape(label, tuple(zip(ring[0::2], ring[1::2])), score))
        if not rings:
            x, y, w, h = a["bbox"]
            page.boxes.append(Box(label, x, y, x + w, y + h, score))
    return [pages[i["id"]] for i in data["images"]]


# ---------- CVAT for images 1.1 ----------

def to_cvat(pages: list[Page], task: str = "first pass", labels: list[str] | None = None) -> str:
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    task_el = ET.SubElement(ET.SubElement(root, "meta"), "task")
    ET.SubElement(task_el, "name").text = task
    ET.SubElement(task_el, "size").text = str(len(pages))
    labels_el = ET.SubElement(task_el, "labels")
    for name in labels or labels_of(pages):
        label = ET.SubElement(labels_el, "label")
        ET.SubElement(label, "name").text = name
        ET.SubElement(label, "attributes")
    for n, page in enumerate(pages):
        image = ET.SubElement(root, "image", id=str(n), name=page.name, width=str(page.width), height=str(page.height))
        for s in page.shapes:
            ET.SubElement(image, "polygon", label=s.label, source=s.source, occluded="0", z_order="0",
                          points=";".join(f"{x:.2f},{y:.2f}" for x, y in s.points))
        for b in page.boxes:
            ET.SubElement(image, "box", label=b.label, source="auto", occluded="0", z_order="0",
                          xtl=f"{b.x0:.2f}", ytl=f"{b.y0:.2f}", xbr=f"{b.x1:.2f}", ybr=f"{b.y1:.2f}")
    ET.indent(root)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def from_cvat(text: str) -> list[Page]:
    root = ET.fromstring(text)
    if root.tag != "annotations":
        raise ValueError("not a CVAT annotation file")
    pages = []
    for image in sorted(root.iter("image"), key=lambda e: int(e.get("id", 0))):
        page = Page(image.get("name"), int(image.get("width")), int(image.get("height")))
        for el in image:
            if el.tag == "polygon":
                points = tuple(tuple(map(float, p.split(","))) for p in el.get("points").split(";"))
                page.shapes.append(Shape(el.get("label"), points, 1.0, el.get("source", "manual")))
            elif el.tag == "box":
                page.boxes.append(Box(el.get("label"), float(el.get("xtl")), float(el.get("ytl")), float(el.get("xbr")), float(el.get("ybr"))))
        pages.append(page)
    return pages


def write(pages: list[Page], folder: str | Path, task: str = "first pass") -> tuple[Path, Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    coco, cvat = folder / "coco.json", folder / "cvat.xml"
    coco.write_text(json.dumps(to_coco(pages)), encoding="utf-8")
    cvat.write_text(to_cvat(pages, task), encoding="utf-8")
    return coco, cvat
