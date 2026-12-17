import json

import numpy as np
import pytest

from firstpass import rules
from firstpass.cache import Cached, key
from firstpass.propose import Fixed, parse_boxes
from firstpass.records import Box


def picture(seed=0):
    return np.random.default_rng(seed).integers(0, 255, (40, 60, 3), dtype=np.uint8)


class Counting:
    def __init__(self):
        self.asked = 0

    def __call__(self, rgb, prompt):
        self.asked += 1
        return [Box(prompt, 1, 2, 30, 20, 0.5)]


def test_the_model_is_asked_once_per_picture_and_question(tmp_path):
    model = Counting()
    cached = Cached(model, tmp_path, "m1")
    first = cached(picture(), "dish")
    again = cached(picture(), "dish")
    assert first == again and model.asked == 1 and (cached.calls, cached.hits) == (1, 1)
    cached(picture(), "face")
    cached(picture(1), "dish")
    assert model.asked == 3


def test_another_model_does_not_reuse_the_answers(tmp_path):
    a, b = Counting(), Counting()
    Cached(a, tmp_path, "m1")(picture(), "dish")
    Cached(b, tmp_path, "m2")(picture(), "dish")
    assert b.asked == 1
    assert key(picture(), "dish", "m1") != key(picture(), "dish", "m2") != key(picture(), "face", "m2")


def test_rules_can_be_rerun_with_no_model_at_all(tmp_path):
    Cached(Counting(), tmp_path, "m1")(picture(), "dish")
    offline = Cached(None, tmp_path, "m1")
    assert offline(picture(), "dish")[0].label == "dish"
    with pytest.raises(LookupError):
        offline(picture(2), "dish")


def test_the_cache_file_says_what_was_asked(tmp_path):
    Cached(Counting(), tmp_path, "m1")(picture(), "dish")
    (path,) = tmp_path.glob("*.json")
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["model"] == "m1" and d["prompt"] == "dish" and d["boxes"][0]["box"] == [1, 2, 30, 20]
    assert not list(tmp_path.glob("*.part"))


def test_a_models_answer_is_repaired_or_dropped():
    text = 'Sure! ```json\n{"boxes": [{"label": "dish", "box": [100, 200, 500, 800]}, {"label": "dish", "box": [900, 900, 700, 1200]},' \
           ' {"label": "dish", "box": [5, 5, 5, 5]}, {"label": "dish"}, {"label": "x", "box": ["a", 1, 2, 3]}]}\n```'
    a, b = parse_boxes(text, 2000, 1000)
    assert (a.x0, a.y0, a.x1, a.y1) == (200, 200, 1000, 800)
    assert (b.x0, b.y0, b.x1, b.y1) == (1400, 900, 1800, 1000)       # corners swapped back, cut at the edge
    assert parse_boxes("no boxes here", 10, 10) == [] and parse_boxes("{broken", 10, 10) == [] and parse_boxes("[1, 2]", 10, 10) == []


def test_fixed_returns_a_copy():
    f = Fixed([Box("a", 0, 0, 1, 1)])
    f(None, "")[:] = []
    assert len(f(None, "")) == 1


def office():
    """A person, a real face on the person, and a poster of a face on the wall."""
    rgb = np.full((200, 300, 3), 200, np.uint8)
    rgb[40:70, 60:90] = [224, 172, 140]                 # skin
    rgb[40:70, 220:250, :] = [40, 90, 200]              # a blue poster
    person, face, poster = Box("person", 40, 30, 110, 190), Box("face", 60, 40, 90, 70), Box("face", 220, 40, 250, 70)
    return rgb, person, face, poster


def test_a_face_must_be_on_a_person():
    rgb, person, face, poster = office()
    kept, dropped = rules.apply([person, face, poster], [{"rule": "inside", "label": "face", "parent": "person", "share": 0.9}])
    assert kept == [person, face]
    assert dropped[0].box == poster and dropped[0].rule == "inside" and "0% inside any person" in dropped[0].why


def test_a_face_must_have_skin_in_it():
    rgb, person, face, poster = office()
    kept, dropped = rules.apply([face, poster], [{"rule": "colour_share", "label": "face", "colour": "skin", "share": 0.12}], rgb)
    assert kept == [face] and dropped[0].box == poster
    with pytest.raises(ValueError):
        rules.apply([face], [{"rule": "colour_share", "label": "face", "colour": "skin", "share": 0.12}])


def test_rules_look_only_at_their_own_label_and_run_in_order():
    rgb, person, face, poster = office()
    small = Box("face", 60, 40, 62, 42)
    todo = [{"rule": "min_area", "label": "face", "pixels": 100}, {"rule": "min_score", "score": 0.5}]
    kept, dropped = rules.apply([person, face, small, Box("person", 0, 0, 10, 10, 0.2)], todo)
    assert kept == [person, face]
    assert [d.rule for d in dropped] == ["min_area", "min_score"]


def test_a_parent_dropped_by_an_earlier_rule_no_longer_counts():
    rgb, person, face, poster = office()
    weak = Box("person", 40, 30, 110, 190, 0.1)
    todo = [{"rule": "min_score", "score": 0.5}, {"rule": "inside", "label": "face", "parent": "person", "share": 0.9}]
    kept, dropped = rules.apply([weak, face], todo)
    assert kept == [] and [d.rule for d in dropped] == ["min_score", "inside"]


def test_a_box_over_most_of_the_picture_can_be_refused():
    rgb = np.zeros((100, 100, 3), np.uint8)
    kept, dropped = rules.apply([Box("logo", 0, 0, 95, 95), Box("logo", 0, 0, 20, 20)], [{"rule": "max_share", "share": 0.5}], rgb)
    assert len(kept) == 1 and "over 50%" in dropped[0].why


def test_an_unknown_rule_is_an_error():
    with pytest.raises(ValueError, match="unknown rule"):
        rules.apply([Box("a", 0, 0, 1, 1)], [{"rule": "magic"}])


def test_skin_colours():
    tones = np.array([[[224, 172, 140], [141, 85, 36], [255, 219, 172]]], np.uint8)
    others = np.array([[[40, 90, 200], [30, 160, 60], [250, 250, 250], [10, 10, 10]]], np.uint8)
    assert rules.skin(tones).all() and not rules.skin(others).any()


def test_a_box_exactly_at_the_size_limit_is_kept():
    kept, _ = rules.apply([Box("face", 0, 0, 10, 10)], [{"rule": "min_area", "pixels": 100}])
    assert len(kept) == 1


def test_a_rule_for_faces_leaves_a_small_person_alone():
    small_person, small_face = Box("person", 0, 0, 5, 5), Box("face", 0, 0, 5, 5)
    kept, dropped = rules.apply([small_person, small_face], [{"rule": "min_area", "label": "face", "pixels": 100}])
    assert kept == [small_person] and dropped[0].box == small_face
