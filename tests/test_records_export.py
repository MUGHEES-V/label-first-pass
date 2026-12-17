import json

import numpy as np
import pytest

from firstpass import export
from firstpass.geometry import fill, iou, outlines, share_inside
from firstpass.records import Box, Page, Shape


def blob(shape=(60, 80)):
    m = np.zeros(shape, bool)
    m[10:30, 20:50] = True
    m[25:45, 40:60] = True
    return m


def pages():
    square = Shape("colony", ((10.0, 10.0), (30.0, 10.0), (30.5, 30.25), (10.0, 30.0)), 0.9)
    tri = Shape("larva", ((5.0, 5.0), (9.0, 5.0), (5.0, 9.0)))
    return [Page("a.jpg", 80, 60, [square, tri], [Box("dish", 1, 2, 70, 55.5, 0.7)]), Page("b.jpg", 40, 30)]


def test_area_and_box_of_an_outline():
    s = Shape("x", ((0, 0), (4, 0), (4, 3), (0, 3)))
    assert s.area == 12 and s.box == (0, 0, 4, 3)
    assert Shape("x", tuple(reversed(s.points))).area == 12      # either winding


def test_shapes_and_boxes_that_cannot_exist_are_refused():
    with pytest.raises(ValueError):
        Shape("x", ((0, 0), (1, 1)))
    with pytest.raises(ValueError):
        Box("x", 5, 5, 5, 9)


def test_a_mask_survives_the_trip_to_an_outline_and_back():
    m = blob()
    (shape,) = outlines(m, "thing")
    assert np.array_equal(fill(shape, *m.shape), m)


def test_simplifying_keeps_the_shape_within_the_tolerance():
    yy, xx = np.mgrid[:200, :200]
    disc = (yy - 100) ** 2 + (xx - 100) ** 2 < 70 ** 2
    exact, rough = outlines(disc, "d")[0], outlines(disc, "d", tolerance=2.0)[0]
    assert len(rough.points) < len(exact.points) / 4
    assert iou(fill(rough, 200, 200), disc) > 0.97


def test_one_outline_per_blob_and_small_ones_can_be_left_out():
    m = blob()
    m[50:52, 2:4] = True
    assert len(outlines(m, "t")) == 2
    assert len(outlines(m, "t", min_area=5)) == 1


def test_a_hole_is_filled():
    m = np.zeros((40, 40), bool)
    m[5:35, 5:35] = True
    m[15:25, 15:25] = False
    assert fill(outlines(m, "ring")[0], 40, 40).sum() == 900


def test_share_inside():
    assert share_inside((0, 0, 10, 10), (5, 0, 20, 10)) == 0.5
    assert share_inside((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert share_inside((2, 2, 4, 4), (0, 0, 10, 10)) == 1


def test_coco_has_the_fields_other_tools_read():
    d = export.to_coco(pages())
    assert [c["name"] for c in d["categories"]] == ["colony", "dish", "larva"]
    assert [i["file_name"] for i in d["images"]] == ["a.jpg", "b.jpg"]
    a = d["annotations"][0]
    assert a["bbox"] == [10.0, 10.0, 20.5, 20.25] and a["iscrowd"] == 0 and a["image_id"] == 1
    assert a["segmentation"] == [[10.0, 10.0, 30.0, 10.0, 30.5, 30.25, 10.0, 30.0]]
    assert a["area"] == pytest.approx(pages()[0].shapes[0].area, abs=0.01)
    assert len({x["id"] for x in d["annotations"]}) == 3
    box = d["annotations"][2]
    assert box["segmentation"] == [] and box["bbox"] == [1.0, 2.0, 69.0, 53.5]
    json.dumps(d)


def same(a, b):
    assert [(p.name, p.width, p.height) for p in a] == [(p.name, p.width, p.height) for p in b]
    for p, q in zip(a, b):
        assert [(s.label, s.points) for s in p.shapes] == [(s.label, s.points) for s in q.shapes]
        assert [(x.label, x.x0, x.y0, x.x1, x.y1) for x in p.boxes] == [(x.label, x.x0, x.y0, x.x1, x.y1) for x in q.boxes]


def test_coco_round_trip():
    same(export.from_coco(json.loads(json.dumps(export.to_coco(pages())))), pages())


def test_cvat_round_trip_and_layout():
    text = export.to_cvat(pages(), task="dishes")
    assert text.startswith('<?xml version="1.0" encoding="utf-8"?>')
    assert "<version>1.1</version>" in text and "<name>dishes</name>" in text
    assert 'points="10.00,10.00;30.00,10.00;30.50,30.25;10.00,30.00"' in text
    assert 'xtl="1.00" ytl="2.00" xbr="70.00" ybr="55.50"' in text
    same(export.from_cvat(text), pages())


def test_a_reviewed_cvat_file_is_read_in_image_order_with_its_sources():
    text = """<annotations><version>1.1</version>
      <image id="1" name="b.jpg" width="40" height="30"></image>
      <image id="0" name="a.jpg" width="80" height="60">
        <polygon label="colony" source="manual" occluded="0" points="1,1;5,1;5,5" z_order="0"></polygon>
      </image></annotations>"""
    a, b = export.from_cvat(text)
    assert (a.name, b.name) == ("a.jpg", "b.jpg") and a.shapes[0].source == "manual"
    with pytest.raises(ValueError):
        export.from_cvat("<other/>")


def test_names_with_special_characters_are_escaped():
    page = Page('a "b" <c> & d.jpg', 10, 10, [Shape("x & y", ((0, 0), (4, 0), (4, 3)))])
    (back,) = export.from_cvat(export.to_cvat([page]))
    assert back.name == page.name and back.shapes[0].label == "x & y"


def test_write_makes_both_files(tmp_path):
    coco, cvat = export.write(pages(), tmp_path / "out")
    same(export.from_coco(json.loads(coco.read_text(encoding="utf-8"))), pages())
    same(export.from_cvat(cvat.read_text(encoding="utf-8")), pages())


def test_run_length_masks_are_refused_not_misread():
    d = export.to_coco(pages())
    d["annotations"][0]["segmentation"] = {"counts": "abc", "size": [60, 80]}
    with pytest.raises(ValueError):
        export.from_coco(d)


def test_with_no_tolerance_every_corner_is_kept():
    import cv2
    m = blob()
    (shape,) = outlines(m, "t", tolerance=0.0)
    found, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    assert shape.points == tuple((float(x), float(y)) for x, y in found[0].reshape(-1, 2))


def test_coco_category_numbers_start_at_one():
    d = export.to_coco(pages())
    assert [c["id"] for c in d["categories"]] == [1, 2, 3]
    assert d["annotations"][0]["category_id"] == 1 and d["annotations"][1]["category_id"] == 3
