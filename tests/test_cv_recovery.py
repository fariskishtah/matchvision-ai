import numpy as np

from matchvision.product.analysis import BallMemory, PossessionState, TeamEvidence, _pale_team
from matchvision.product.shot_detection import shot_candidates


def test_track_team_abstains_after_expiry_and_on_conflicting_evidence():
    history = TeamEvidence()
    assert history.update(0, "A") == "A"
    assert history.update(.08, "A") == "A"
    assert history.update(.16, None) == "A"
    assert history.update(.24, "B") is None
    assert history.update(.32, None) is None
    assert history.update(1.2, None) is None


def test_light_torso_evidence_survives_saturated_detail():
    frame = np.full((80, 80, 3), 135, dtype=np.uint8)
    frame[17:38, 33:42] = (28, 22, 155)
    kit = {"A": np.array([224, 224, 220]), "B": np.array([155, 22, 28])}
    assert _pale_team(frame, (0, 0, 80, 80), kit) == "A"
    frame[:40] = (58, 109, 71)
    assert _pale_team(frame, (0, 0, 80, 80), kit) is None


def test_temporal_possession_never_skips_a_nearer_unknown_player():
    poss = PossessionState(.075, 1, 1, temporal=True)
    known = {"team": "A", "track_id": 1, "foot_x": 460, "foot_y": 400, "box": [450, 340, 480, 400]}
    unknown = {"team": None, "track_id": 2, "foot_x": 443, "foot_y": 400, "box": [430, 340, 449, 400]}
    ball = {"x": 445, "y": 398, "status": "observed", "confidence": .8}
    assert poss.update(ball, [known], 1280, 720, .12)[0] == "A"
    assert poss.update(ball, [known, unknown], 1280, 720, .12) == ("unknown", "nearest_player_team_unknown")


def test_ball_prediction_abstains_outside_playback_image():
    ball = BallMemory()
    for i, x in enumerate([1260, 1275]):
        ball.update(i, {"x": x, "y": 300, "confidence": .8})
    assert ball.update(2, None)["status"] == "unknown"


def test_shot_cues_are_not_merged_across_a_hard_cut():
    player = {"team": "A", "track_id": 1, "box": [50, 140, 100, 240]}
    def frame(t, x, *, cut=False):
        return {"time_seconds": t, "ball_x": x, "ball_y": 238, "ball_status": "observed",
                "ball_confidence": .9, "players": [player], "possession_reason": "camera_cut" if cut else "test"}

    first = [frame(0, 75), frame(.08, 78), frame(.16, 212)]
    second = [frame(.2, 75, cut=True), frame(.28, 78), frame(.36, 219)]
    cues = shot_candidates(first + second, 1280)
    assert [cue["start"] for cue in cues] == [.08, .28]


def test_annotated_range_stays_on_the_same_revision(tmp_path, monkeypatch):
    import hashlib
    from fastapi.testclient import TestClient
    from matchvision.product import api, db

    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "range.sqlite3")
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    with TestClient(api.app) as client:
        db.execute("INSERT INTO matches(id,title,team_a,team_b,color_a,color_b,original_path,file_name,file_bytes,"
                   "duration,width,height,fps) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("match", "Fixture", "A", "B", "#000000", "#ffffff", "none", "none", 0, 2, 320, 180, 30))
        run = db.enqueue("match", {})
        db.execute("UPDATE jobs SET status='completed' WHERE id=?", (run,))
        raw = tmp_path / "annotated.mp4"
        raw.write_bytes(b"0123456789")
        db.execute("INSERT INTO artifacts(id,match_id,job_id,kind,path) VALUES (?,?,?,?,?)",
                   (db.new_id(), "match", run, "annotated", str(raw)))
        empty = hashlib.sha256(b"[]").hexdigest()[:12]
        first = client.get(f"/api/matches/match/video/annotated?revision={run}-{empty}", headers={"Range": "bytes=8-"})
        assert (first.status_code, first.content) == (206, b"89")
        db.execute("INSERT INTO corrections(id,match_id,target_type,target_id,field,new_value,reason) "
                   "VALUES (?,?,?,?,?,?,?)", (db.new_id(), "match", "possession_segment", "a", "team",
                                               '{"start": 0, "end": 1, "team": "A"}', "review"))
        key = api.match_analysis("match")["review_revision"]
        (tmp_path / f"reviewed_{key}.mp4").write_bytes(b"review")
        same = client.get(f"/api/matches/match/video/annotated?revision={run}-{empty}", headers={"Range": "bytes=8-"})
        latest = client.get(f"/api/matches/match/video/annotated?revision={run}-{key}", headers={"Range": "bytes=3-"})
        assert (same.status_code, same.content) == (206, b"89")
        assert (latest.status_code, latest.content) == (206, b"iew")


def test_reviewed_eleven_a_side_shot_updates_supported_xg(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import pytest
    from matchvision.product import api, db

    if not (api.ROOT / "models/xg/xg_event_model.joblib").exists():
        pytest.skip("local event xG checkpoint is missing")
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "xg.sqlite3")
    with TestClient(api.app) as client:
        db.execute("INSERT INTO matches(id,title,team_a,team_b,color_a,color_b,original_path,file_name,file_bytes,"
                   "duration,width,height,fps,match_type) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("match", "Fixture", "A", "B", "#000000", "#ffffff", "none", "none", 0, 2, 320, 180, 30,
                    "eleven_a_side"))
        payload = {"time_seconds": 1.0, "team": "A", "x": 109, "y": 40}
        saved = client.post("/api/matches/match/shots", json=payload)
        assert saved.status_code == 201
        assert 0 < saved.json()["xg"] < 1 and saved.json()["source"] == "manual_video_review"
        report = client.get("/api/matches/match/analysis").json()
        assert report["events"][0]["id"] == saved.json()["id"]
        assert report["summary"]["xg_verified_manual_shots"] == {"A": round(saved.json()["xg"], 3), "B": None}
        assert report["shot_candidates"] == []
