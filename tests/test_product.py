"""Product contracts. Synthetic clips test file handling, not vision accuracy."""
from __future__ import annotations

import json
import subprocess
import cv2
import numpy as np

from fastapi.testclient import TestClient
import pytest

from matchvision.product.analysis import BallMemory, PossessionState, _jersey_rgb
from matchvision.product import api, db
from matchvision.product.settings import load_settings, validate_analysis
from matchvision.product.video import VideoError, probe_video, render_reviewed_video


def test_ball_states_are_explicit() -> None:
    memory = BallMemory(max_gap=2)
    assert memory.update(0, None)["status"] == "unknown"
    assert memory.update(1, {"x": 10, "y": 20, "confidence": .8})["status"] == "observed"
    memory.update(2, {"x": 12, "y": 21, "confidence": .7})
    predicted = memory.update(3, None)
    assert (predicted["x"], predicted["y"], predicted["confidence"], predicted["status"]) == (14.0, 22.0, None, "predicted")
    assert predicted["source"] == "temporal_extrapolation"
    assert memory.update(5, None)["status"] == "unknown"


def test_goal_clip_false_ball_location_is_rejected() -> None:
    """Coordinates are taken from the licensed goal clip around the 6.4 s shot."""
    memory = BallMemory(max_gap=3)
    sequence = [(775, 436, .85), (769, 425, .90), (24, 340, .43),
                (824, 317, .65), (834, 338, .34), (708, 329, .63)]
    states = [memory.update(i, [{"x": x, "y": y, "confidence": confidence}],
                            1280, 720, "generic_coco")
              for i, (x, y, confidence) in enumerate(sequence)]
    assert states[4]["status"] == "unreliable_candidate"
    assert states[4]["x"] is None
    assert states[4]["rejection_reason"] == "candidate_outside_motion_gate"
    assert states[5]["status"] == "observed" and states[5]["x"] == 708


def test_white_jersey_is_retained_against_green_pitch() -> None:
    frame = np.full((100, 100, 3), (45, 130, 35), dtype=np.uint8)
    frame[20:60, 35:65] = (230, 232, 235)
    color = _jersey_rgb(frame, (20, 10, 80, 90), allow_pale=True)
    assert color is not None and min(color) > 200


def test_possession_needs_observed_ball_and_team() -> None:
    engine = PossessionState(distance_fraction=.1, confirmation_frames=2, grace_frames=1)
    players = [{"team": "A", "foot_x": 50, "foot_y": 50},
               {"team": "B", "foot_x": 180, "foot_y": 180}]
    ball = {"status": "observed", "x": 51, "y": 51, "confidence": .8}
    assert engine.update(ball, players, 200, 200, .1)[0] == "unknown"
    assert engine.update(ball, players, 200, 200, .1)[0] == "A"
    assert engine.update({"status": "predicted", "x": 52, "y": 52, "confidence": None}, players, 200, 200, .1)[0] == "A"
    assert engine.update({"status": "unknown", "x": None, "y": None, "confidence": None}, players, 200, 200, .1)[0] == "unknown"


def test_settings_reject_invalid_model_and_limits() -> None:
    values = load_settings()["analysis"].copy()
    values["model"] = "missing"
    with pytest.raises(ValueError):
        validate_analysis(values)
    values = load_settings()["analysis"].copy()
    values["frame_stride"] = 0
    with pytest.raises(ValueError):
        validate_analysis(values)


def test_probe_rejects_non_video(tmp_path) -> None:
    bad = tmp_path / "fake.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(VideoError):
        probe_video(bad)


def test_reviewed_video_renders_correction_state(tmp_path) -> None:
    source = tmp_path / "raw.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "color=c=green:s=320x180:r=4", "-t", "1", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(source)], check=True, timeout=20)
    images = []
    for state in ("A", "B"):
        destination = tmp_path / f"reviewed_{state}.mp4"
        render_reviewed_video(source, destination, [{"possession": state, "ball_status": "observed"}] * 4)
        capture = cv2.VideoCapture(str(destination))
        ok, frame = capture.read()
        capture.release()
        assert ok and frame is not None
        images.append(frame[:50, :320].copy())
    assert np.mean(cv2.absdiff(images[0], images[1])) > .1


def test_evidence_assessment_marks_missing_players_insufficient() -> None:
    frames = [{"ball_status": "observed", "players": []} for _ in range(10)]
    result = api.evidence_assessment(frames, {"unknown": 10})
    assert result["level"] == "insufficient"
    assert result["coverage"]["people_frames"] == 0
    assert result["coverage"]["ball_candidate_frames"] == 1


def test_upload_job_review_export_and_delete(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(db, "DATA_DIR", tmp_path / "product")
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "product" / "test.sqlite3")
    monkeypatch.setattr(api, "DATA_DIR", tmp_path / "product")
    sample = tmp_path / "sample.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=green:s=320x180:r=25",
                    "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(sample)], check=True, timeout=20)
    with TestClient(api.app) as client:
        created = client.post("/api/matches", files={"file": ("fixture.mp4", sample.read_bytes(), "video/mp4")},
                              data={"title": "Fixture", "team_a": "A", "team_b": "B", "competition": " LaLiga "})
        assert created.status_code == 201, created.text
        match_id = created.json()["match"]["id"]
        assert created.json()["match"]["competition"] == "LaLiga"
        assert [match["id"] for match in client.get("/api/matches", params={"search": "laliga"}).json()] == [match_id]
        assert client.patch(f"/api/matches/{match_id}", json={"competition": "Bundesliga"}).json()["competition"] == "Bundesliga"
        assert client.patch(f"/api/matches/{match_id}", json={"competition": None}).json()["competition"] is None
        thumbnail = client.get(f"/api/matches/{match_id}/thumbnail")
        assert thumbnail.status_code == 200 and thumbnail.headers["content-type"] == "image/jpeg"
        job = client.post(f"/api/matches/{match_id}/analyze", json={"end_seconds": 1, "profile": "shot_review"})
        assert job.status_code == 202, job.text
        assert job.json()["params"]["image_size"] == 1600
        assert job.json()["params"]["frame_stride"] == 1
        job_id = job.json()["job_id"]
        assert client.get(f"/api/jobs/{job_id}").json()["status"] == "queued"
        assert client.post(f"/api/jobs/{job_id}/cancel").json()["status"] == "cancelled"
        retry = client.post(f"/api/jobs/{job_id}/retry")
        assert retry.status_code == 202
        assert client.post(f"/api/jobs/{retry.json()['job_id']}/cancel").status_code == 200
        correction = client.post(f"/api/matches/{match_id}/possession-corrections",
                                 json={"start": 0, "end": .5, "team": "A", "reason": "unit fixture"})
        assert correction.status_code == 201
        assert len(client.get(f"/api/matches/{match_id}/corrections").json()) == 1
        shot = client.post(f"/api/matches/{match_id}/shots", json={
            "time_seconds": 1, "team": "A", "x": 100, "y": 40})
        assert shot.status_code == 201 and shot.json()["xg"] is None
        changed = client.patch(f"/api/events/{shot.json()['id']}", json={
            "time_seconds": 1, "team": "A", "x": 99, "y": 40})
        assert changed.status_code == 200 and changed.json()["x"] == 99
        assert any(item["target_type"] == "event" for item in
                   client.get(f"/api/matches/{match_id}/corrections").json())
        export = client.get(f"/api/matches/{match_id}/export/timeline.csv")
        assert export.status_code == 200 and "frame_number" in export.text
        # A stored sample supplies known image coordinates for the calibration contract.
        db.execute("UPDATE jobs SET status='completed', finished_at=CURRENT_TIMESTAMP WHERE id=?", (job_id,))
        db.execute("INSERT INTO analysis_frames(match_id,job_id,frame_number,time_seconds,ball_status,"
                   "possession,possession_reason,players_json) VALUES (?,?,?,?,?,?,?,?)",
                   (match_id, job_id, 0, 0, "unknown", "unknown", "fixture",
                    json.dumps([{"track_id": 1, "team": "A", "box": [150, 60, 170, 90]}])))
        points = [(0, 0), (100, 0), (100, 60), (0, 60), (50, 30)]
        pixels = [(.1, .1), (.9, .1), (.9, .9), (.1, .9), (.5, .5)]
        landmarks = [{"image_x": px, "image_y": py, "pitch_x": x, "pitch_y": y}
                     for (px, py), (x, y) in zip(pixels, points)]
        url = f"/api/matches/{match_id}/runs/{job_id}/frames/0/calibration"
        saved = client.put(url, json={"length": 100, "width": 60, "landmarks": landmarks})
        assert saved.status_code == 200, saved.text
        assert saved.json()["players"][0]["point"] == pytest.approx([50, 30])
        assert client.get(url).json() == saved.json()
        assert any(item["target_type"] == "pitch_calibration" for item in
                   client.get(f"/api/matches/{match_id}/corrections").json())
        assert client.delete(f"/api/matches/{match_id}").status_code == 204
        assert client.get(f"/api/matches/{match_id}").status_code == 404


def test_ball_requires_consecutive_evidence_for_weak_reacquisition() -> None:
    ball = BallMemory()
    ball.update(0, {"x": 10, "y": 10, "confidence": .9})
    candidate = {"x": 500, "y": 300, "confidence": .5}
    assert ball.update(9, candidate)["status"] == "unreliable_candidate"
    assert ball.update(11, candidate)["status"] == "unreliable_candidate"
    assert ball.update(12, candidate)["status"] == "observed"


def test_possession_intervals_include_review_boundary_and_stop_at_trim() -> None:
    from matchvision.product.possession import possession_intervals

    rows = [
        {"time_seconds": 1, "possession": "A", "possession_reason": "near_player"},
        {"time_seconds": 1.2, "possession": "A", "possession_reason": "manual_review"},
        {"time_seconds": 1.4, "possession": "unknown", "possession_reason": "camera_cut"},
    ]
    segments = possession_intervals(rows, 1.5, .2)
    assert [item["state"] for item in segments] == ["A", "A", "unknown"]
    assert [item["reviewed"] for item in segments] == [False, True, False]
    assert segments[-1]["end"] == 1.5


def test_pitch_calibration_requires_independent_landmark_to_align() -> None:
    from matchvision.product.calibration import fit_pitch, project

    pixels = [[.1, .1], [.9, .1], [.9, .9], [.1, .9], [.5, .5]]
    meters = [[0, 0], [100, 0], [100, 60], [0, 60], [50, 30]]
    transform, error = fit_pitch(pixels, meters)
    assert error < .001
    assert project(transform, (.5, .5)) == pytest.approx((50, 30))
    meters[-1] = [45, 30]
    with pytest.raises(ValueError, match="fifth landmark"):
        fit_pitch(pixels, meters)


def test_installed_xg_model_uses_shot_geometry() -> None:
    if not (api.ROOT / "models/xg/xg_event_model.joblib").exists():
        pytest.skip("Local event-data xG checkpoint is not installed")
    near = api.estimate_xg(api.ShotCreate(team="A", time_seconds=1, x=112, y=40))
    far = api.estimate_xg(api.ShotCreate(team="A", time_seconds=2, x=82, y=16))
    assert 0 < far < near < 1


def test_possession_expires_if_controller_disappears_and_withholds_on_switch() -> None:
    engine = PossessionState(distance_fraction=.1, confirmation_frames=2, grace_frames=2)
    team_a = {"team": "A", "track_id": 1, "foot_x": 50, "foot_y": 50}
    team_b = {"team": "B", "track_id": 2, "foot_x": 50, "foot_y": 50}
    ball = {"status": "observed", "x": 50, "y": 50, "confidence": .8}
    engine.update(ball, [team_a], 200, 200, .1)
    assert engine.update(ball, [team_a], 200, 200, .1)[0] == "A"
    assert engine.update(ball, [team_b], 200, 200, .1)[0] == "unknown"
    assert engine.update(ball, [team_b], 200, 200, .1)[0] == "B"
    assert engine.update({"status": "unknown"}, [], 200, 200, .1)[0] == "unknown"


def test_overhead_possession_does_not_skip_an_unclassified_nearer_player() -> None:
    engine = PossessionState(distance_fraction=.1, confirmation_frames=2, grace_frames=3, overhead=True)
    players = [{"team": "A", "foot_x": 61, "foot_y": 50}, {"team": None, "foot_x": 53, "foot_y": 50}]
    ball = {"status": "observed", "x": 50, "y": 50, "confidence": .8}
    assert engine.update(ball, players, 1280, 720, .1) == ("unknown", "nearest_player_team_unknown")


def test_possible_shot_requires_observed_release_and_respects_cuts() -> None:
    from matchvision.product.shot_detection import shot_candidates

    player = {"team": "A", "track_id": 1, "box": [640, 245, 770, 450]}
    frames = [
        {"time_seconds": t, "ball_status": "observed", "ball_confidence": .8,
         "ball_x": x, "ball_y": y, "players": [player], "possession_reason": "test"}
        for t, x, y in [(6.0, 780, 428), (6.1, 775, 425), (6.43, 708, 320)]
    ]
    assert len(shot_candidates(frames, 1280)) == 1
    cut = {**frames[2], "original_possession_reason": "camera_cut"}
    assert shot_candidates(frames[:2] + [cut], 1280) == []
    predicted = {**frames[2], "ball_status": "predicted"}
    assert shot_candidates(frames[:2] + [predicted], 1280) == []
    replay = {**frames[2], "play_state": "non_play"}
    assert shot_candidates(frames[:2] + [replay], 1280) == []

    # A replay transition cannot supply a teammate reception for the live shot.
    after = {**frames[2], "time_seconds": frames[2]["time_seconds"] + .2,
             "play_state": "non_play", "controller_track": 2, "possession": "A"}
    assert shot_candidates(frames + [after], 1280)[0]["classification"] == "possible_shot"

    # If an unassigned player is nearest, the farther teammate is not the shooter.
    unassigned = {"team": None, "track_id": 2, "box": [690, 245, 760, frames[1]["ball_y"]]}
    assert shot_candidates([frames[0], {**frames[1], "players": [player, unassigned]}, frames[2]], 1280) == []


def test_head_sized_false_ball_is_rejected_without_rejecting_ground_control() -> None:
    from matchvision.product.analysis import looks_like_player_head

    staff = {"box": [1135, 324, 1202, 469], "confidence": .88}
    head = {"box": [1157, 322, 1173, 338], "x": 1165, "y": 330, "confidence": .51}
    assert looks_like_player_head(head, [staff], 720)
    assert not looks_like_player_head({**head, "confidence": .8}, [staff], 720)
    at_feet = {**head, "box": [1157, 458, 1173, 474], "y": 466}
    assert not looks_like_player_head(at_feet, [staff], 720)
    assert not looks_like_player_head(head, [{**staff, "confidence": .5}], 720)


def test_close_possession_waits_for_second_observation_through_one_predicted_gap() -> None:
    engine = PossessionState(.075, 2, 2)
    player = {"team": "A", "track_id": 7, "box": [600, 20, 1000, 550], "foot_x": 800, "foot_y": 550}
    observed = {"status": "observed", "confidence": .7, "x": 950, "y": 520}
    predicted = {**observed, "status": "predicted"}
    assert engine.update(observed, [player], 1280, 720, .12)[0] == "unknown"
    assert engine.update(predicted, [player], 1280, 720, .12) == ("unknown", "pending_confirmation_through_gap")
    assert engine.update(observed, [player], 1280, 720, .12)[0] == "A"


def test_close_release_needs_two_consistent_shrinking_regions() -> None:
    from matchvision.product.ball_recovery import Blob, confirm_close_release

    turf = np.full((720, 1280, 3), (51, 88, 42), np.uint8)
    first, following = turf.copy(), turf.copy()
    cv2.ellipse(first, (860, 461), (39, 18), 20, 0, 360, (157, 154, 142), -1)
    cv2.ellipse(following, (733, 403), (23, 11), 20, 0, 360, (190, 181, 169), -1)
    anchor = Blob(987, 524, 62 * 52, 62, 52)
    path = confirm_close_release(first, following, anchor, .083)
    assert path is not None
    assert path[0].point == pytest.approx([860, 461], abs=2)
    assert path[1].point == pytest.approx([733, 403], abs=2)
    assert confirm_close_release(first, first, anchor, .083) is None


def test_aerial_ball_ignores_camera_shift_of_stationary_pitch_marking() -> None:
    from matchvision.product.aerial_ball import AerialBallEvidence

    width, height = 1280, 720
    texture = np.random.default_rng(228).integers(50, 98, (height // 6, width // 6), dtype=np.uint8)
    grass = cv2.resize(texture, (width, height), interpolation=cv2.INTER_LINEAR)
    pitch = cv2.merge((grass - 27, grass, grass - 20))
    cv2.circle(pitch, (445, 280), 4, (190, 185, 180), -1)
    for with_ball in (False, True):
        detector = AerialBallEvidence()
        hits = []
        for i in range(6):
            matrix = np.float32([[1, 0, i * 2], [0, 1, 0]])
            frame = cv2.warpAffine(pitch, matrix, (width, height))
            if with_ball:
                cv2.circle(frame, (620 + i * 12, 325), 3, (230, 225, 212), -1)
            hit = detector.observe(frame, [], 1.0, .08)
            if hit is not None:
                hits.append((i, hit))
        if with_ball:
            assert hits
            for i, hit in hits:
                assert hit.point == pytest.approx([620 + i * 12, 325], abs=1)
        else:
            assert not hits


def test_shot_can_use_motion_evidence_without_fabricated_model_confidence() -> None:
    from matchvision.product.shot_detection import shot_candidates

    player = {"team": "A", "track_id": 17, "box": [767, 91, 1118, 559]}
    frames = [
        {"time_seconds": 3.67, "ball_status": "observed", "ball_confidence": .8,
         "ball_x": 971, "ball_y": 532, "players": [player], "possession_reason": "near_player"},
        {"time_seconds": 3.754, "ball_status": "observed", "ball_confidence": .8,
         "ball_x": 987, "ball_y": 522, "players": [player], "possession_reason": "near_player"},
        {"time_seconds": 3.837, "ball_status": "observed", "ball_confidence": None,
         "ball_source": "close_release_motion", "ball_x": 860, "ball_y": 460, "players": [player],
         "possession_reason": "ball_in_release"},
    ]
    result = shot_candidates(frames, 1280)
    assert len(result) == 1
    assert result[0]["evidence"] == "close_release_motion"
    frames[2]["ball_status"] = "predicted"
    assert shot_candidates(frames, 1280) == []
