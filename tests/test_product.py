"""Product contracts. Synthetic clips test file handling, not vision accuracy."""
from __future__ import annotations

import subprocess

from fastapi.testclient import TestClient
import pytest

from matchvision.product.analysis import BallMemory, PossessionState
from matchvision.product import api, db
from matchvision.product.settings import load_settings, validate_analysis
from matchvision.product.video import VideoError, probe_video


def test_ball_states_are_explicit() -> None:
    memory = BallMemory(max_gap=2)
    assert memory.update(0, None)["status"] == "unknown"
    assert memory.update(1, {"x": 10, "y": 20, "confidence": .8})["status"] == "observed"
    memory.update(2, {"x": 12, "y": 21, "confidence": .7})
    assert memory.update(3, None) == {"x": 14.0, "y": 22.0, "confidence": None, "status": "predicted"}
    assert memory.update(5, None)["status"] == "unknown"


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
                              data={"title": "Fixture", "team_a": "A", "team_b": "B"})
        assert created.status_code == 201, created.text
        match_id = created.json()["match"]["id"]
        job = client.post(f"/api/matches/{match_id}/analyze", json={"end_seconds": 1})
        assert job.status_code == 202, job.text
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
        assert client.delete(f"/api/matches/{match_id}").status_code == 204
        assert client.get(f"/api/matches/{match_id}").status_code == 404
