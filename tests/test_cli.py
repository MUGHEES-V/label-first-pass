import json

import numpy as np
from PIL import Image

from scene import dish
from firstpass import cli, export
from firstpass.records import Page, Shape


def test_dish_writes_both_files_and_a_picture(tmp_path, monkeypatch):
    from firstpass.dish import Settings
    monkeypatch.setattr(cli, "SETTINGS", Settings())
    d = dish(blobs=12)
    Image.fromarray(d.rgb).save(tmp_path / "plate.png")
    assert cli.main(["dish", str(tmp_path / "plate.png"), "--out", str(tmp_path / "out"), "--label", "colony", "--cup", "hough"]) == 0
    (page,) = export.from_coco(json.loads((tmp_path / "out" / "coco.json").read_text(encoding="utf-8")))
    assert page.name == "plate.png" and len(page.shapes) == 12 and {s.label for s in page.shapes} == {"colony"}
    assert len(export.from_cvat((tmp_path / "out" / "cvat.xml").read_text(encoding="utf-8"))[0].shapes) == 12
    assert (tmp_path / "out" / "plate_outlined.jpg").exists()


def test_no_dish_is_exit_code_1_unless_the_whole_picture_is_asked_for(tmp_path, capsys, monkeypatch):
    from firstpass.dish import Settings
    monkeypatch.setattr(cli, "SETTINGS", Settings())
    rgb = np.full((200, 200, 3), 120, np.uint8)
    rgb[90:110, 90:110] = 240
    Image.fromarray(rgb).save(tmp_path / "flat.png")
    assert cli.main(["dish", str(tmp_path / "flat.png"), "--out", str(tmp_path / "a"), "--cup", "hough"]) == 1
    assert "no dish found" in capsys.readouterr().err
    assert cli.main(["dish", str(tmp_path / "flat.png"), "--out", str(tmp_path / "b"), "--no-dish"]) == 0
    assert len(export.from_coco(json.loads((tmp_path / "b" / "coco.json").read_text(encoding="utf-8")))[0].shapes) == 1
    assert cli.main(["dish", str(tmp_path / "flat.png"), "--out", str(tmp_path / "c"), "--cup", "none"]) == 0


def square(x, y, s=10):
    return Shape("c", ((x, y), (x + s, y), (x + s, y + s), (x, y + s)))


def test_review_reads_either_format_and_counts(tmp_path, capsys):
    first = [Page("a.jpg", 100, 100, [square(10, 10), square(50, 50)])]
    truth = [Page("a.jpg", 100, 100, [square(10, 10), square(70, 10)]), Page("b.jpg", 50, 50, [square(5, 5)])]
    (tmp_path / "first.xml").write_text(export.to_cvat(first), encoding="utf-8")
    (tmp_path / "truth.json").write_text(json.dumps(export.to_coco(truth)), encoding="utf-8")
    assert cli.main(["review", str(tmp_path / "first.xml"), str(tmp_path / "truth.json")]) == 0
    out = capsys.readouterr().out
    assert "a.jpg: 1 accepted, 0 adjusted, 1 deleted, 1 added" in out
    assert "b.jpg: 0 accepted, 0 adjusted, 0 deleted, 1 added" in out
    assert "3 true outlines; the first pass left 3 corrections" in out


def test_bad_input_is_exit_code_2(tmp_path, capsys):
    assert cli.main(["dish", str(tmp_path / "none.png"), "--out", str(tmp_path)]) == 2
    assert "could not run" in capsys.readouterr().err
    assert cli.main(["review", str(tmp_path / "none.xml"), str(tmp_path / "none.xml")]) == 2
    assert cli.main(["dish"]) == 2 and cli.main([]) == 2


def test_the_command_line_uses_the_frozen_settings():
    from dataclasses import fields
    from firstpass.dish import Settings
    from firstpass.frozen import _FILE, SETTINGS
    assert _FILE.exists()
    stored = json.loads(_FILE.read_text(encoding="utf-8"))["settings"]
    assert set(stored) == {f.name for f in fields(Settings)} and SETTINGS == Settings(**stored)


def test_a_photo_stored_on_its_side_is_turned_upright(tmp_path):
    im = Image.fromarray(np.zeros((20, 30, 3), np.uint8))
    exif = im.getexif()
    exif[274] = 6
    im.save(tmp_path / "side.jpg", exif=exif)
    assert cli.load(str(tmp_path / "side.jpg")).shape == (30, 20, 3)


def test_dish_can_name_each_outline_by_its_hue(tmp_path, monkeypatch):
    import cv2
    from firstpass.dish import Settings
    monkeypatch.setattr(cli, "SETTINGS", Settings(open=0.0, min_area=0.0))
    rgb = np.full((200, 300, 3), 50, np.uint8)
    cv2.circle(rgb, (70, 100), 15, (255, 128, 0), -1)      # orange, hue 15
    cv2.circle(rgb, (220, 100), 15, (255, 230, 0), -1)     # yellow, hue 27
    Image.fromarray(rgb).save(tmp_path / "cup.png")
    args = ["dish", str(tmp_path / "cup.png"), "--out", str(tmp_path / "out"), "--no-dish", "--by-hue", "orange,yellow", "--hue-cut", "21"]
    assert cli.main(args) == 0
    (page,) = export.from_coco(json.loads((tmp_path / "out" / "coco.json").read_text(encoding="utf-8")))
    named = sorted((s.box[0], s.label) for s in page.shapes)
    assert [label for _, label in named] == ["orange", "yellow"]
    assert cli.main(args[:-3] + ["orange", "--hue-cut", "21"]) == 2       # one name is not enough


def test_the_colour_gate_can_be_turned_off(tmp_path, monkeypatch):
    from firstpass.dish import Settings
    monkeypatch.setattr(cli, "SETTINGS", Settings(open=0.0, min_area=0.0, hue_low=5, hue_high=40, min_saturation=100))
    rgb = np.full((200, 200, 3), 40, np.uint8)
    rgb[90:110, 90:110] = 230                                  # a grey thing: no colour at all
    Image.fromarray(rgb).save(tmp_path / "grey.png")
    for flag, want in (([], 0), (["--any-colour"], 1)):
        out = tmp_path / f"out{len(flag)}"
        assert cli.main(["dish", str(tmp_path / "grey.png"), "--out", str(out), "--cup", "none"] + flag) == 0
        pages = export.from_coco(json.loads((out / "coco.json").read_text(encoding="utf-8")))
        assert len(pages[0].shapes) == want
