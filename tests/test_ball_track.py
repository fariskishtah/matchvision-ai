import numpy as np

from matchvision.product.analysis import above_grass, grass_top
from matchvision.product.ball_track import PossessionReplay, stretches, track_ball

W, H = 1920, 1080


def rows_with(candidates_per_sample, step=.08, **extra):
    return [{"time_seconds": round(i * step, 3), "frame_number": i * 2, "play_state": "live", "possession_reason": "x",
             "ball_status": "unknown", "ball_x": None, "ball_y": None, "ball_candidates": cands, **extra}
            for i, cands in enumerate(candidates_per_sample)]


def ball(x, y, confidence, size=14):
    return {"x": x, "y": y, "confidence": confidence, "size": size, "source": "test"}


def test_weak_moving_ball_beats_a_strong_isolated_false_box():
    samples = [[ball(400 + 20 * i, 600, .15)] for i in range(10)]
    samples[5].append(ball(1500, 200, .9))  # a shirt or advert, seen once
    rows = track_ball(rows_with(samples), W, H)
    assert rows[5]["ball_status"] == "observed" and abs(rows[5]["ball_x"] - 500) < 1
    assert all(r["ball_status"] == "observed" for r in rows)


def test_a_single_confident_box_alone_is_not_a_ball():
    samples = [[] for _ in range(10)]
    samples[4] = [ball(900, 500, .95)]
    rows = track_ball(rows_with(samples), W, H)
    assert all(r["ball_x"] is None for r in rows)


def test_missed_samples_inside_a_chain_are_estimated_between_its_ends():
    samples = [[ball(300 + 30 * i, 500, .4)] if i not in (4, 5, 6) else [] for i in range(12)]
    rows = track_ball(rows_with(samples), W, H)
    assert rows[5]["ball_status"] == "estimated" and abs(rows[5]["ball_x"] - 450) < 1


def test_a_jump_no_ball_could_make_is_not_linked():
    samples = [[ball(100, 500, .3)] for _ in range(4)] + [[ball(1800, 500, .3)] for _ in range(4)]
    rows = track_ball(rows_with(samples), W, H)
    # Two separate chains, each observed where it was seen, nothing drawn across the jump.
    assert [r["ball_x"] for r in rows] == [100] * 4 + [1800] * 4


def test_chains_do_not_cross_a_camera_cut_or_a_non_play_view():
    samples = [[ball(500 + 10 * i, 500, .3)] for i in range(9)]
    rows = rows_with(samples)
    rows[3]["possession_reason"] = "camera_cut"
    rows[6].update(play_state="non_play", ball_candidates=None)
    assert [len(s) for s in stretches(rows)] == [3, 3, 2]


def test_motion_balls_and_older_jobs_are_left_alone():
    samples = [[ball(400 + 20 * i, 600, .3)] for i in range(6)]
    rows = rows_with(samples)
    rows[2].update(ball_status="observed", ball_source="close_release_motion", ball_x=11.0, ball_y=12.0)
    track_ball(rows, W, H)
    assert (rows[2]["ball_x"], rows[2]["ball_source"]) == (11.0, "close_release_motion")
    old = [{"time_seconds": 0, "ball_status": "observed", "ball_x": 5.0, "ball_y": 6.0}]
    assert track_ball(old, W, H)[0]["ball_x"] == 5.0


def test_possession_is_replayed_from_stored_players_and_the_new_ball():
    params = {"possession_distance_fraction": .075, "confirmation_frames": 2, "missing_ball_grace_frames": 3,
              "ball_association_confidence": .12}
    player = {"track_id": 7, "team": "A", "class": "person", "box": [480, 400, 540, 600]}
    rows = [{"play_state": "live", "possession_reason": "x", "ball_status": "observed", "ball_x": 515.0, "ball_y": 598.0,
             "ball_confidence": .5, "ball_source": "test", "players": [player]} for _ in range(4)]
    replay = PossessionReplay(W, H, params)
    for row in rows:
        replay.step(row)
    assert rows[-1]["possession"] == "A"


def test_candidates_above_the_grass_edge_are_off_the_pitch():
    frame = np.zeros((H, W, 3), np.uint8)
    frame[:300] = (120, 120, 120)  # stands
    frame[300:] = (40, 160, 60)  # grass (BGR)
    top = grass_top(frame)
    assert top is not None and all(abs(t - 300) <= 12 for t in top)
    assert above_grass({"x": 900, "y": 200}, top, W, H)
    assert not above_grass({"x": 900, "y": 296}, top, W, H)  # a ball on the far touchline
    assert not above_grass({"x": 900, "y": 700}, top, W, H)
