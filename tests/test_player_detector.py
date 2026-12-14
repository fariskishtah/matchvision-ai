import numpy as np
import pytest

from matchvision.product.analysis import player_class_ids, player_mask
from matchvision.product.settings import load_settings, validate_analysis

COCO = {0: "person", 1: "bicycle", 32: "sports ball"}
SOCCERNET = {0: "person", 1: "ball", 2: "referee"}
FOOTBALL_V5 = {0: "ball", 1: "red_team", 2: "white_team"}


def test_player_classes_exclude_ball_and_referee():
    assert player_class_ids(COCO) == [0]
    assert player_class_ids(SOCCERNET) == [0]
    assert player_class_ids(FOOTBALL_V5) == [1, 2]
    assert player_class_ids({0: "ball"}) == []


def test_player_mask_applies_class_and_confidence():
    classes = np.array([0, 32, 0, 0], dtype=float)
    confidences = np.array([.9, .9, .2, .25])
    assert player_mask(classes, confidences, COCO, .25).tolist() == [True, False, False, True]


def test_default_config_uses_separate_player_detector():
    analysis = load_settings()["analysis"]
    assert analysis["model"] == "soccernet_broadcast"  # ball model, chosen on the 49-frame broadcast reference
    assert analysis["player_ball_weight"] == .7
    assert analysis["player_model"] == "coco_medium"  # 97.0% player recall, +16 points ball recall with the ball model
    assert analysis["player_image_size"] == 1280


def test_player_model_settings_are_validated():
    analysis = load_settings()["analysis"]
    with pytest.raises(ValueError, match="player model"):
        validate_analysis({**analysis, "player_model": "missing"})
    with pytest.raises(ValueError, match="player_image_size"):
        validate_analysis({**analysis, "player_image_size": 4000})
    legacy = {key: value for key, value in analysis.items() if key not in ("player_model", "player_image_size")}
    validate_analysis(legacy)


def _player(shirt_bgr, stripe_bgr=None):
    frame = np.full((120, 60, 3), (60, 140, 60), np.uint8)  # grass
    frame[10:110, 10:50] = shirt_bgr
    if stripe_bgr is not None:
        frame[36:46, 10:50] = stripe_bgr  # chest band, as on Zamalek's shirt
    return frame, (10, 10, 50, 110)


def test_white_shirt_with_red_stripes_is_the_white_team():
    from matchvision.product.analysis import _rgb, kit_team
    colors = {"A": _rgb("#d3262b"), "B": _rgb("#eeeeee")}
    frame, box = _player((235, 235, 235), stripe_bgr=(40, 40, 210))
    assert kit_team(frame, box, colors, allow_pale=True, gap=38) == "B"
    red_frame, red_box = _player((40, 40, 210))
    assert kit_team(red_frame, red_box, colors, allow_pale=True, gap=38) == "A"


def test_two_detectors_on_one_ball_give_one_candidate():
    from matchvision.product.analysis import merge_ball_candidates
    candidates = [{"x": 100, "y": 50, "confidence": .3, "source": "soccernet_broadcast"},
                  {"x": 104, "y": 52, "confidence": .6, "source": "generic_coco"},
                  {"x": 400, "y": 50, "confidence": .2, "source": "generic_coco"}]
    merged = merge_ball_candidates(candidates, 12)
    assert [(c["x"], c["source"]) for c in merged] == [(104, "generic_coco"), (400, "generic_coco")]


def test_player_ball_weight_is_a_fraction():
    import pytest
    from matchvision.product.settings import load_settings, validate_analysis
    analysis = load_settings()["analysis"].copy()
    validate_analysis({**analysis, "player_ball_weight": .5})
    for bad in (1.5, -0.1, True, "half"):
        with pytest.raises(ValueError):
            validate_analysis({**analysis, "player_ball_weight": bad})


def test_overhead_jobs_keep_the_model_they_were_validated_on():
    from matchvision.product.api import OVERHEAD_MODEL, params_for_match
    match = {"duration": 60.0, "fps": 25.0}
    overhead = params_for_match(match, {"camera_view": "overhead_sunlit"})
    assert overhead["model"] == OVERHEAD_MODEL and "player_ball_weight" not in overhead
    standard = params_for_match(match, {})
    assert standard["model"] == "soccernet_broadcast" and standard["player_ball_weight"] == .7
