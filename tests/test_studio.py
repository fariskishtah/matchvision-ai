"""Protect match isolation, anchored annotations and ordered render output."""
from io import BytesIO
import subprocess

from fastapi.testclient import TestClient
from PIL import Image

from matchvision.product import api, db, studio_video


def test_studio_ordered_export_and_audit(tmp_path, monkeypatch):
    for module in (api, db, studio_video):
        monkeypatch.setattr(module, "DATA_DIR", tmp_path / "product")
    monkeypatch.setattr(db, "DB_PATH", db.DATA_DIR / "test.sqlite3")
    source = tmp_path / "fixture.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
        "-i", "color=c=green:s=320x180:r=30:d=2",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-c:v", "libx264", "-c:a", "aac", "-pix_fmt", "yuv420p", str(source),
    ], check=True, timeout=20)
    with TestClient(api.app) as client:
        def upload(name):
            response = client.post("/api/matches", files={"file": ("fixture.mp4", source.read_bytes(), "video/mp4")},
                                   data={"title": name})
            assert response.status_code == 201
            return response.json()["match"]["id"]

        match = upload("Test match")
        sibling = upload("Other match")
        route = f"/api/matches/{match}/studio"

        def save(payload):
            response = client.post(f"{route}/items", json=payload)
            assert response.status_code == 201, response.text
            return response.json()["id"]

        tag = save({"kind": "tag", "category": "Pass", "time": .22, "team": "A",
                    "outcome": "complete", "note": "=1+1"})
        drawing = save({"kind": "drawing", "shape": "zone", "start": .10, "end": .50,
                        "color": "#ff4433", "thickness": .018, "points": [[.2, .2], [.8, .8]]})
        first = save({"kind": "clip", "title": "Early", "start": 0, "end": 1})
        second = save({"kind": "clip", "title": "Late", "start": 1, "end": 2})
        playlist = save({"kind": "playlist", "title": "Late to early", "clips": [second, first]})
        assert client.delete(f"{route}/items/{second}").status_code == 409
        assert client.delete(f"/api/matches/{sibling}/studio/items/{tag}").status_code == 404
        assert client.post(f"/api/matches/{sibling}/studio/items",
                           json={"kind": "playlist", "title": "Wrong match", "clips": [first]}).status_code == 422
        assert client.put(f"{route}/items/{tag}", json={"kind": "tag", "category": "Pass", "team": "A",
                                                        "time": 3}).status_code == 422
        png = client.get(f"{route}/drawings/{drawing}.png")
        assert png.status_code == 200
        assert Image.open(BytesIO(png.content)).getpixel((64, 36))[:3] == (255, 68, 51)
        stats = client.get(f"/api/matches/{match}/analysis").json()["pass_analysis"]["A"]
        assert (stats["attempted"], stats["completion"], stats["xa"]) == (1, 1, None)
        event_csv = client.get(f"/api/matches/{match}/export/events.csv").text
        assert "manual_tag" in event_csv and "'=1+1" in event_csv
        response = client.get(f"{route}/exports/{playlist}.mp4")
        assert response.status_code == 200, response.text if response.status_code != 200 else ""
        exported = tmp_path / "playlist.mp4"
        exported.write_bytes(response.content)

        def pixel(seconds):
            frame = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(seconds),
                                             "-i", str(exported), "-frames:v", "1", "-f", "image2pipe",
                                             "-c:v", "png", "-threads", "1", "-"], timeout=20)
            return Image.open(BytesIO(frame)).getpixel((64, 36))

        assert pixel(.25)[1] > pixel(.25)[0]
        assert pixel(1.25)[0] > pixel(1.25)[1]
        assert pixel(1.75)[1] > pixel(1.75)[0]
        assert db.one("SELECT COUNT(*) AS count FROM corrections WHERE match_id=?", (match,))["count"] == 5
        assert not list(db.DATA_DIR.rglob(".studio-*"))


def test_reviewed_pass_xa_follows_eligible_shot():
    from matchvision.product.studio import scoped_pass_summary

    tag = {"id": "pass", "kind": "tag", "category": "Pass", "team": "A", "outcome": "complete",
           "time": 2, "run_id": "run1", "sender": 1, "receiver": 2, "assisted_shot": "shot"}
    shot = {"id": "shot", "kind": "shot", "team": "A", "time_seconds": 4, "xg": .25}
    result = scoped_pass_summary([tag], [shot])["A"]
    assert result["xa"] == .25
    assert result["edges"] == [{"run_id": "run1", "sender": 1, "receiver": 2, "count": 1}]
    assert scoped_pass_summary([tag], [{**shot, "team": "B"}])["A"]["xa"] is None


def test_shot_cue_review_state_is_scoped_to_a_run(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "cue.sqlite3")
    job_id = "test-run"
    sample = {"team": "A", "track_id": 7, "start": 1.0, "end": 1.2}
    cue = api._candidate_id(job_id, sample)
    assert cue != api._candidate_id("next-run", sample)
    monkeypatch.setattr(api, "match_analysis", lambda _: {"shot_candidates": [{**sample, "id": cue}]})
    with TestClient(api.app) as client:
        db.execute("INSERT INTO matches(id,title,team_a,team_b,color_a,color_b,original_path,file_name,file_bytes,"
                   "duration,width,height,fps) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("match", "Fixture", "A", "B", "#000000", "#ffffff", "none", "none", 0, 2, 320, 180, 30))
        route = f"/api/matches/match/shot-candidates/{cue}"
        assert client.put(route, json={"status": "dismissed"}).json()["status"] == "dismissed"
        assert api._candidate_decisions("match")[cue] == "dismissed"
        assert client.put(route, json={"status": "pending"}).json()["status"] == "pending"
        assert api._candidate_decisions("match")[cue] == "pending"
