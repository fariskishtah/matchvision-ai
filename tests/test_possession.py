from matchvision.possession import Ball, Player, PossessionEstimator


def test_confirmation_and_unknown_are_counted():
    e = PossessionEstimator(0.1, 2, 0)
    p = [Player(7, "A", 20, 20)]
    assert e.update(Ball(20, 19), p, 100, 100)["team"] == "unknown"
    assert e.update(Ball(20, 19), p, 100, 100)["team"] == "A"
    result = e.update(Ball(90, 90), p, 100, 100)
    assert result["team"] == "unknown"
    assert result["reason"] == "ball_too_far"
    assert result["counts"] == {"A": 1, "B": 0, "unknown": 2}


def test_short_occlusion_then_unknown():
    e = PossessionEstimator(0.1, 1, 1)
    p = [Player(1, "B", 10, 10)]
    e.update(Ball(10, 10), p, 100, 100)
    assert e.update(None, p, 100, 100)["team"] == "B"
    assert e.update(None, p, 100, 100)["team"] == "unknown"
