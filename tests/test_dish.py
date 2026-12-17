import numpy as np
import pytest

from scene import dish
from firstpass.dish import Circle, Settings, cut_necks, find_dish, fit_circle, noise, outline_dish, refine, things
from firstpass.records import Box
from firstpass.review import compare_maps, number


def review(d, shapes):
    return compare_maps(number(shapes, *d.numbered.shape), d.numbered)


def test_the_dish_is_found():
    for seed in range(3):
        d = dish(seed=seed)
        c = find_dish(d.rgb)
        assert c is not None
        # the outer edge of the drawn rim, which is a few pixels wide
    assert abs(c.x - d.centre[0]) < 1.5 and abs(c.y - d.centre[1]) < 1.5 and 0 <= c.r - d.radius < 4.5


def test_no_circle_no_dish():
    flat = np.full((300, 300, 3), 120, np.uint8)
    assert find_dish(flat) is None


def test_every_blob_is_outlined_and_nothing_else():
    d = dish(blobs=30)
    r = review(d, outline_dish(d.rgb, Circle(*d.centre, d.radius)))
    assert r.deleted == 0 and r.added == 0 and r.accepted + r.adjusted == 30
    assert r.accepted >= 27


def test_without_shrinking_the_circle_the_rim_becomes_things():
    d = dish()
    circle = Circle(*d.centre, d.radius)
    with_rule = review(d, outline_dish(d.rgb, circle))
    without = review(d, outline_dish(d.rgb, circle, Settings(shrink=0.0)))
    found = review(d, outline_dish(d.rgb, find_dish(d.rgb)))
    assert found.deleted == 0 and found.added == 0
    assert with_rule.deleted == 0 and without.deleted >= 1
    assert without.corrections > with_rule.corrections


def test_uneven_light_is_not_a_thing():
    d = dish(blobs=0, rim=False)
    assert outline_dish(d.rgb, Circle(*d.centre, d.radius)) == []


def test_an_empty_dish_stays_empty_however_low_the_noise():
    d = dish(blobs=0)
    quiet = (d.rgb // 4 * 4).astype(np.uint8)
    assert outline_dish(quiet, Circle(*d.centre, d.radius)) == []


def test_the_threshold_and_size_settings_are_used():
    d = dish()
    circle = Circle(*d.centre, d.radius)
    assert len(outline_dish(d.rgb, circle, Settings(floor=200.0))) == 0
    assert len(outline_dish(d.rgb, circle, Settings(min_area=0.002))) < d.count
    region = circle.mask(*d.numbered.shape, 0.06)
    assert things(d.rgb, region, d.radius, Settings(open=0.05)).sum() < things(d.rgb, region, d.radius).sum()


def test_noise_is_the_scaled_median_deviation():
    far = np.array([[1.0, 2.0, 3.0, 4.0, 100.0]])
    assert noise(far, np.ones((1, 5), bool)) == pytest.approx(1.4826)
    assert noise(far, np.zeros((1, 5), bool)) == 0.0


def test_with_no_circle_the_whole_picture_is_searched():
    d = dish(rim=False)
    crop = d.rgb[120:280, 120:280]
    truth = d.numbered[120:280, 120:280]
    whole = [n for n in np.unique(truth) if n and (d.numbered == n).sum() == (truth == n).sum()]
    shapes = outline_dish(crop, None)
    r = compare_maps(number(shapes, 160, 160), truth)
    assert r.accepted + r.adjusted >= len(whole) > 0


def test_touching_blobs_are_cut_apart_only_when_asked():
    import cv2
    mask = np.zeros((80, 120), np.uint8)
    cv2.circle(mask, (40, 40), 18, 1, -1)
    cv2.circle(mask, (72, 40), 18, 1, -1)          # the two discs overlap by a few pixels
    numbered = cut_necks(mask.astype(bool), 4)
    assert len(np.unique(numbered)) - 1 == 2
    assert (numbered[40, 25:45] == numbered[40, 30]).all() and numbered[40, 30] > 0 and numbered[40, 30] != numbered[40, 80] > 0
    alone = np.zeros((80, 80), np.uint8)
    cv2.circle(alone, (40, 40), 20, 1, -1)
    assert len(np.unique(cut_necks(alone.astype(bool), 4))) - 1 == 1


def test_circle_helpers():
    c = Circle(50, 40, 20)
    m = c.mask(100, 100)
    assert m[40, 50] and m[40, 69] and not m[40, 71]
    assert c.mask(100, 100, 0.5).sum() < m.sum() / 3.5
    b = c.box()
    assert (b.x0, b.y0, b.x1, b.y1, b.label) == (30, 20, 70, 60, "dish")
    back = Circle.from_box(Box("dish", 10, 20, 110, 100))
    assert (back.x, back.y, back.r) == (60, 60, 40)


def test_a_circle_through_points():
    a = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    c = fit_circle(30 + 12 * np.cos(a), -5 + 12 * np.sin(a))
    assert (round(c.x, 6), round(c.y, 6), round(c.r, 6)) == (30, -5, 12)


def test_a_rough_circle_is_moved_onto_the_edge():
    d = dish(blobs=10)
    better = refine(d.rgb, Circle(d.centre[0] + 5, d.centre[1] - 4, d.radius - 6))
    assert abs(better.x - d.centre[0]) < 1.5 and abs(better.y - d.centre[1]) < 1.5 and 0 <= better.r - d.radius < 4.5
    flat = np.full((200, 200, 3), 100, np.uint8)
    rough = Circle(100, 100, 50)
    assert refine(flat, rough) == rough


def test_the_found_circle_is_on_the_edge_every_time():
    for seed in range(6):
        d = dish(blobs=12, seed=seed)
        c = find_dish(d.rgb)
        assert abs(c.x - d.centre[0]) < 1.0 and abs(c.y - d.centre[1]) < 1.0, seed


def test_touching_things_stay_one_unless_splitting_is_asked_for():
    import cv2
    rgb = np.full((200, 200, 3), 180, np.uint8)
    cv2.circle(rgb, (80, 100), 22, (40, 40, 40), -1)
    cv2.circle(rgb, (118, 100), 22, (40, 40, 40), -1)
    assert len(outline_dish(rgb, None)) == 1
    assert len(outline_dish(rgb, None, Settings(split=True))) == 2


def test_a_thing_much_larger_than_the_blur_is_found_whole():
    import cv2
    from firstpass.dish import background
    rgb = np.full((300, 300, 3), 180, np.uint8)
    cv2.circle(rgb, (150, 150), 70, (40, 40, 40), -1)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    keep = np.ones((300, 300), bool)
    keep[60:240, 60:240] = False
    back = background(lab, keep, 5.0)
    assert np.abs(back[150, 150] - lab[0, 0]).max() < 0.5          # far from any background, still the background colour
    disc = np.zeros((300, 300), np.uint8)
    cv2.circle(disc, (150, 150), 70, 1, -1)
    m = things(rgb, np.ones((300, 300), bool), 150)
    assert np.logical_and(m, disc).sum() / np.logical_or(m, disc).sum() > 0.97


def test_working_on_a_smaller_copy_gives_the_same_things_in_full_size_pixels():
    d = dish(size=800, blobs=20, seed=3)
    circle = Circle(*d.centre, d.radius)
    full = outline_dish(d.rgb, circle)
    half = outline_dish(d.rgb, circle, Settings(work=400))
    r = compare_maps(number(half, 800, 800), d.numbered)
    assert len(half) == len(full) == 20 and r.deleted == 0 and r.added == 0
    assert max(max(p) for s in half for p in s.points) < 800
    assert outline_dish(d.rgb, circle, Settings(work=1000)) == full      # no copy when the photo is already small enough


def test_the_seed_spacing_decides_whether_touching_things_are_cut_and_pieces_keep_their_place():
    import cv2
    from firstpass.dish import Settings, outline_dish
    rgb = np.full((200, 200, 3), 40, np.uint8)
    cv2.circle(rgb, (80, 130), 15, (220, 220, 220), -1)      # two touching discs of different size, low in the picture
    cv2.circle(rgb, (105, 130), 12, (220, 220, 220), -1)
    together = outline_dish(rgb, None, Settings(open=0.0, min_area=0.0, split=True, neck=0.5))
    apart = outline_dish(rgb, None, Settings(open=0.0, min_area=0.0, split=True, neck=0.05))
    assert len(together) == 1
    assert len(apart) == 2
    assert all(113 <= y <= 147 and 63 <= x <= 119 for s in apart for x, y in s.points)
