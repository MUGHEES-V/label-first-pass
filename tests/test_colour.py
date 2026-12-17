import cv2
import numpy as np

from firstpass.colour import median_hue, name_by_hue
from firstpass.records import Shape


def square(x, y, s=10):
    return Shape("larva", ((x, y), (x + s, y), (x + s, y + s), (x, y + s)))


def picture():
    rgb = np.full((60, 100, 3), 255, np.uint8)
    rgb[10:21, 10:21] = [255, 128, 0]          # orange, hue 15
    rgb[10:21, 50:61] = [255, 230, 0]          # yellow, hue 27
    return rgb


def test_hue_is_read_inside_the_outline_only():
    rgb = picture()
    rgb[8:23, 8:23][~np.pad(np.ones((11, 11), bool), 2)] = [0, 0, 255]       # a blue frame just outside
    assert abs(median_hue(rgb, square(10, 10)) - 15) <= 1


def test_naming_by_hue():
    named = name_by_hue(picture(), [square(10, 10), square(50, 50 - 40)], cut=21, below="orange", above="yellow")
    assert [s.label for s in named] == ["orange", "yellow"]
    assert named[0].points == square(10, 10).points


def test_the_colour_gate_keeps_coloured_things_and_drops_paper_and_pen():
    from firstpass.dish import Settings, outline_dish
    rgb = np.full((300, 300, 3), 60, np.uint8)
    cv2.circle(rgb, (60, 60), 12, (230, 170, 20), -1)       # orange: hue about 21
    cv2.circle(rgb, (150, 150), 12, (235, 235, 230), -1)    # white paper
    cv2.circle(rgb, (240, 240), 12, (10, 10, 10), -1)       # black pen
    plain = outline_dish(rgb, None, Settings(open=0.0, min_area=0.0))
    gated = outline_dish(rgb, None, Settings(open=0.0, min_area=0.0, hue_low=10, hue_high=35, min_saturation=120))
    assert len(plain) == 3
    assert len(gated) == 1 and abs(gated[0].box[0] - 48) <= 2
