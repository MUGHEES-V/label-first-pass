import numpy as np

from firstpass.records import Shape
from firstpass.review import Review, compare, compare_maps, number, pair


def square(x, y, side=20, label="c"):
    return Shape(label, ((x, y), (x + side - 1, y), (x + side - 1, y + side - 1), (x, y + side - 1)))


def test_each_kind_of_correction_is_counted():
    truth = [square(10, 10), square(60, 10), square(110, 10), square(10, 60)]
    first = [square(10, 10),              # the same: accepted
             square(64, 10),              # shifted by four: overlap 0.67, adjusted
             square(125, 10),             # shifted by fifteen: overlap 0.14, so one deleted and one added
             square(150, 150)]            # nothing there: deleted;   the fourth true square is missed: added
    r = compare(first, truth, 200, 200)
    assert r == Review(accepted=1, adjusted=1, deleted=2, added=2)
    assert r.truth == 4 and r.first_pass == 4 and r.corrections == 5
    assert r.recall == 0.5 and r.precision == 0.5


def test_one_true_shape_takes_one_partner_only():
    truth = [square(10, 10, 40)]
    first = [square(10, 10, 40), square(12, 12, 36)]
    assert compare(first, truth, 100, 100) == Review(accepted=1, adjusted=0, deleted=1, added=0)
    maps = number(first, 100, 100), number(truth, 100, 100)
    assert len(pair(*maps)) == 1
    halves = [Shape("c", ((10, 10), (29, 10), (29, 49), (10, 49))), Shape("c", ((30, 10), (49, 10), (49, 49), (30, 49)))]
    whole = number([Shape("c", ((10, 10), (49, 10), (49, 49), (10, 49)))], 100, 100)
    assert len(pair(number(halves, 100, 100), whole, 0.45)) == 1     # each half qualifies alone; only one is taken


def test_the_best_overlap_is_paired_first():
    first, truth = np.zeros((10, 40), np.int32), np.zeros((10, 40), np.int32)
    truth[:, 0:10], truth[:, 10:20] = 1, 2
    first[:, 2:14] = 1          # overlaps truth 1 by 8 columns of 14 and truth 2 by 4 of 18
    assert pair(first, truth) == [(1, 1, 80 / 140)]


def test_empty_sides():
    assert compare([], [], 10, 10) == Review(0, 0, 0, 0)
    assert compare([square(0, 0, 5)], [], 10, 10) == Review(0, 0, 1, 0)
    assert compare([], [square(0, 0, 5)], 10, 10) == Review(0, 0, 0, 1)
    assert Review(0, 0, 0, 0).recall == 1.0 and Review(0, 0, 0, 0).precision == 1.0


def test_the_two_thresholds_are_used():
    truth, first = [square(10, 10)], [square(14, 10)]        # overlap 0.667
    assert compare(first, truth, 50, 50, match=0.5, accept=0.6).accepted == 1
    assert compare(first, truth, 50, 50, match=0.7).added == 1
    exactly = np.zeros((1, 3), np.int32), np.zeros((1, 3), np.int32)
    exactly[0][0, :2], exactly[1][0, 1:] = 1, 1                  # overlap exactly one third
    assert compare_maps(*exactly, match=1 / 3, accept=1 / 3).accepted == 1


def test_reviews_add_up():
    assert Review(1, 2, 3, 4) + Review(10, 20, 30, 40) == Review(11, 22, 33, 44)
    assert Review(1, 2, 3, 4).to_dict() == {"accepted": 1, "adjusted": 2, "deleted": 3, "added": 4}


from firstpass.review import box_iou, compare_boxes, pair_boxes


def test_box_overlap():
    a = np.array([[0, 0, 10, 10], [5, 5, 15, 15]])
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [0, 0, 5, 10]])
    m = box_iou(a, b)
    assert m.shape == (2, 3)
    assert m[0, 0] == 1 and m[0, 1] == 0 and m[0, 2] == 0.5 and np.isclose(m[1, 0], 25 / 175)


def test_overlapping_true_boxes_are_paired_one_to_one():
    truth = np.array([[0, 0, 10, 10], [2, 0, 12, 10]])        # two larvae lying across each other
    first = np.array([[0, 0, 10, 10]])
    assert compare_boxes(first, truth) == Review(accepted=1, adjusted=0, deleted=0, added=1)
    assert pair_boxes(first, truth)[0][:2] == (0, 0)
    both = np.array([[2, 0, 12, 10], [0, 0, 10, 10]])
    assert compare_boxes(both, truth) == Review(accepted=2, adjusted=0, deleted=0, added=0)


def test_box_review_counts_and_thresholds():
    truth = np.array([[0, 0, 10, 10], [50, 50, 60, 60], [100, 100, 110, 110]])
    first = np.array([[0, 0, 10, 10], [52, 50, 62, 60], [200, 200, 210, 210]])     # exact, overlap 0.667, nothing there
    assert compare_boxes(first, truth) == Review(accepted=1, adjusted=1, deleted=1, added=1)
    assert compare_boxes(first, truth, match=0.7).adjusted == 0
    assert compare_boxes(first, truth, accept=0.6).accepted == 2
    assert compare_boxes(np.zeros((0, 4)), truth) == Review(0, 0, 0, 3)
    assert compare_boxes(first, np.zeros((0, 4))) == Review(0, 0, 3, 0)
