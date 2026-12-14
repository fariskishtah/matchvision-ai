"""Full-match contracts: possession headline, shirt numbers, overlay labels, windows and resume."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient
import numpy as np
import pytest

from matchvision.product import api, db
from matchvision.product.jersey_numbers import NumberEvidence, parse_number
from matchvision.product.overlay import ball_label, draw_overlay, player_label, team_colors
from matchvision.product.possession import possession_headline, possession_intervals, timeline_state


def interval(state: str, duration: float, reviewed: bool = False) -> dict:
    return {"state": state, "duration": duration, "reviewed": reviewed, "frames": 1, "start": 0, "end": duration}


def test_possession_is_carried_through_passes_until_the_other_team_wins_it() -> None:
    # A has it 20 s, the ball is loose 8 s (a pass), A again 10 s, then B 10 s.
    result = possession_headline([interval("A", 20), interval("free", 8), interval("A", 10), interval("B", 10)])
    assert result["team_seconds"] == {"A": 38, "B": 10}
    assert result["percent"] == {"A": 80, "B": 20} and result["evidence"] == "measured"
    assert result["confirmed_control_seconds"] == 40


def test_long_loose_spells_and_stoppages_end_possession() -> None:
    result = possession_headline([interval("A", 10), interval("unknown", 100), interval("B", 10),
                                  interval("non_play", 30), interval("unknown", 20)])
    # A keeps it only 12 s into the long unknown spell; nothing is carried across the stoppage.
    assert result["team_seconds"] == {"A": 22, "B": 10}
    assert result["seconds"]["non_play"] == 30 and result["live_seconds"] == 140


def test_headline_reports_fifty_to_eighty_and_sums_to_hundred() -> None:
    for a, b, expected in [(1, 2, {"A": 30, "B": 70}), (44, 56, {"A": 40, "B": 60}), (51, 49, {"A": 50, "B": 50}),
                           (9, 1, {"A": 80, "B": 20}), (1, 9, {"A": 20, "B": 80}), (64, 36, {"A": 60, "B": 40}),
                           (66, 34, {"A": 70, "B": 30}), (74, 26, {"A": 70, "B": 30}), (76, 24, {"A": 80, "B": 20})]:
        result = possession_headline([interval("A", a), interval("B", b)] * 3)
        assert result["percent"] == expected and sum(result["percent"].values()) == 100


def test_headline_is_fifty_fifty_without_enough_control() -> None:
    result = possession_headline([interval("A", 3), interval("unknown", 100)])
    assert result["status"] == "ok" and result["evidence"] == "none" and result["percent"] == {"A": 50, "B": 50}
    empty = possession_headline([interval("non_play", 60)])
    assert empty["control_coverage"] is None and empty["percent"] == {"A": 50, "B": 50}


def test_possession_windows_follow_the_match() -> None:
    from matchvision.product.possession import possession_windows
    windows = possession_windows([interval("A", 50), interval("B", 10), interval("B", 45), interval("A", 15)], 0, 120, 60)
    assert [w["percent"] for w in windows] == [{"A": 80, "B": 20}, {"A": 20, "B": 80}]
    quiet = possession_windows([interval("A", 2), interval("unknown", 58)], 0, 60, 60)
    assert quiet[0]["percent"] is None


def test_timeline_keeps_free_ball_and_non_play_apart_from_unknown() -> None:
    assert timeline_state({"possession": "unknown", "possession_reason": "no_nearby_verified_team"}) == "free"
    assert timeline_state({"possession": "unknown", "possession_reason": "ball_not_confidently_observed"}) == "unknown"
    assert timeline_state({"possession": "A", "possession_reason": "near_player", "play_state": "non_play"}) == "non_play"
    # A reviewer's decision wins over the automatic view classification.
    assert timeline_state({"possession": "B", "possession_reason": "manual_review", "play_state": "non_play"}) == "B"
    rows = [{"time_seconds": t, "possession": "unknown", "possession_reason": "non_play_view", "play_state": "non_play"}
            for t in (0, 1)] + [{"time_seconds": 2, "possession": "A", "possession_reason": "near_player"}]
    assert [item["state"] for item in possession_intervals(rows, 3, 1)] == ["non_play", "A"]


def test_number_needs_agreeing_reads_and_conflicts_revoke_it() -> None:
    evidence = NumberEvidence()
    assert evidence.add(0, 31, "A") is None
    assert evidence.add(3, 31, "A") is None
    assert evidence.add(6, None, "A") is None
    assert evidence.add(9, 31, "A") == 31
    assert evidence.add(24, 8, "A") is None  # one disagreeing read: misread or ID switch
    assert evidence.confirmed is None


def test_conflicting_reads_never_confirm_a_number() -> None:
    # Recorded on the Egyptian clip: Al Ahly's #10 read as 31, and #14 read as 74.
    for reads in ([31, 31, 10, 31], [14, 74, 74, 74, 74]):
        evidence = NumberEvidence()
        for index, number in enumerate(reads):
            evidence.add(index * 3, number, "A")
        assert evidence.confirmed is None


def test_number_is_revoked_when_the_track_changes_team() -> None:
    evidence = NumberEvidence()
    for index in range(3):
        evidence.add(index * 3, 7, "B")
    assert evidence.confirmed == 7
    evidence.observe_team("A")
    assert evidence.confirmed is None


def test_pending_number_does_not_cross_a_team_change() -> None:
    evidence = NumberEvidence()
    evidence.add(0, 7, "A")
    evidence.add(3, 7, "A")
    assert evidence.add(6, 7, "B") is None


def test_unsampled_time_does_not_extend_team_control() -> None:
    frames = [{"time_seconds": t, "possession": team, "possession_reason": "near_player"}
              for t, team in [(2, "A"), (3, "A"), (12, "B")]]
    intervals = possession_intervals(frames, 20, 1, start_seconds=0)
    assert [(r["state"], r["duration"]) for r in intervals] == [
        ("unknown", 2), ("A", 2), ("unknown", 8), ("B", 1), ("unknown", 7)]
    assert possession_headline(intervals)["control_coverage"] == .15
    assert possession_headline(intervals)["team_seconds"] == {"A": 2 + 8, "B": 1 + 7}


def test_number_parser_rejects_non_shirt_text() -> None:
    assert parse_number("31") == 31 and parse_number(" 7 ") == 7
    assert parse_number("0") is None and parse_number("07") is None and parse_number("123") is None
    assert parse_number("EMIRATES") is None


def test_tracker_id_is_never_presented_as_a_shirt_number() -> None:
    assert player_label({"track_id": 31, "team": "A"}) == "A"
    assert player_label({"track_id": 31, "team": "B", "number": None}) == "B"
    assert player_label({"track_id": 4, "team": "A", "number": 31}) == "A · 31"
    assert player_label({"track_id": 5, "team": None}) is None
    assert player_label({"track_id": 6, "team": "A", "class": "referee"}) is None


def test_ball_label_shows_evidence_state() -> None:
    observed = {"x": 10, "y": 10, "status": "observed", "confidence": .8, "size": 40, "source": "football_v5"}
    assert ball_label(observed, 1920) == "Ball"
    assert ball_label({**observed, "size": 9}, 1920) == "Ball · distant"
    assert ball_label({**observed, "confidence": .2}, 1920) == "Ball · distant"
    assert ball_label({**observed, "status": "predicted", "confidence": None}, 1920) == "Ball · estimated"
    assert ball_label({**observed, "status": "unknown", "x": None}, 1920) is None
    assert ball_label({**observed, "status": "unreliable_candidate"}, 1920) is None


def test_overlay_draws_a_single_on_ball_label() -> None:
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    players = [{"track_id": 1, "team": "A", "box": (100, 200, 160, 400), "number": 9},
               {"track_id": 2, "team": "B", "box": (400, 200, 460, 400)}]
    draw_overlay(image, players, {"x": 130, "y": 395, "status": "observed", "confidence": .7, "size": 14},
                 1, team_colors("#ff0000", "#ffffff"), "Possession: A")
    amber = np.all(image == (0, 230, 255), axis=2)
    assert amber[:, :200].any() and not amber[:, 300:].any()


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "full.sqlite3")
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    api._ANALYSIS_CACHE.clear()
    with TestClient(api.app) as test_client:
        db.execute("INSERT INTO matches(id,title,team_a,team_b,color_a,color_b,original_path,file_name,file_bytes,"
                   "duration,width,height,fps) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("m", "Fixture", "A", "B", "#ff0000", "#ffffff", "none", "none", 0, 400, 1280, 720, 25))
        params = {"model": "football_v5", "frame_stride": 25, "start_seconds": 0, "end_seconds": 400}
        db.execute("INSERT INTO jobs(id,match_id,status,stage,params,finished_at) VALUES "
                   "('run','m','completed','completed',?,CURRENT_TIMESTAMP)", (json.dumps(params),))
        rows = []
        for second in range(400):
            team = "A" if second % 4 < 3 else "B"
            players = [{"track_id": 5, "team": team, "box": [10, 10, 40, 90], "number": 10 if second > 100 else None}]
            rows.append(("m", "run", second * 25, float(second), "observed", 20.0, 80.0, .6, "football_v5", 1, None,
                         team, "near_player", json.dumps(players), 12.0, 5, "live" if second < 380 else "non_play"))
        with db.connect() as connection:
            connection.executemany(
                "INSERT INTO analysis_frames(match_id,job_id,frame_number,time_seconds,ball_status,ball_x,ball_y,"
                "ball_confidence,ball_source,ball_candidate_count,ball_rejection_reason,possession,possession_reason,"
                "players_json,ball_size,controller_track,play_state) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        yield test_client


def test_long_run_returns_light_frames_but_complete_exports(client, monkeypatch) -> None:
    monkeypatch.setattr(api, "FULL_FRAME_LIMIT", 100)
    report = client.get("/api/matches/m/analysis").json()
    assert report["frames_complete"] is False and all(frame["players"] == [] for frame in report["frames"])
    headline = report["summary"]["possession_headline"]
    assert headline["percent"] == {"A": 80, "B": 20} and headline["seconds"]["non_play"] == 20
    windows = report["possession_windows"]
    assert len(windows) == 7 and windows[0]["start"] == 0 and windows[-1]["end"] == 400
    assert all(w["percent"] == {"A": 80, "B": 20} for w in windows[:3]) and report["possession_carried"][0]["team"] == "A"
    timeline = client.get("/api/matches/m/export/timeline.csv").text.strip().splitlines()
    assert len(timeline) == 401 and "timeline_state" in timeline[0]
    tracks = client.get("/api/matches/m/export/player_tracks.csv").text.strip().splitlines()
    assert len(tracks) == 401 and "number" in tracks[0]
    stats = client.get("/api/matches/m/export/match_stats.csv").text
    assert "possession_percent" in stats.splitlines()[0]


def test_frame_window_applies_reviewed_numbers_only_to_that_track(client) -> None:
    window = client.get("/api/matches/m/frames", params={"start": 50, "end": 60}).json()
    assert len(window["frames"]) == 11 and window["frames"][0]["players"][0].get("number") is None
    assert client.put("/api/matches/m/runs/run/tracks/5/number", json={"number": 31}).status_code == 200
    assert client.put("/api/matches/m/runs/run/tracks/99/number", json={"number": 7}).status_code == 404
    player = client.get("/api/matches/m/frames", params={"start": 200, "end": 201}).json()["frames"][0]["players"][0]
    assert (player["number"], player["number_source"]) == (31, "manual_review")
    client.put("/api/matches/m/runs/run/tracks/5/number", json={"number": None})
    player = client.get("/api/matches/m/frames", params={"start": 200, "end": 201}).json()["frames"][0]["players"][0]
    assert player["number"] is None and player["number_source"] == "manual_cleared"
    assert client.get("/api/matches/m/frames", params={"start": 0, "end": 500}).status_code == 422


def test_retry_resumes_a_checkpointed_job_instead_of_starting_over(client) -> None:
    checkpoint = {"next_frame": 3000, "segment": 2, "processed": 120, "last_track_id": 40}
    db.execute("INSERT INTO jobs(id,match_id,status,stage,params,checkpoint) VALUES (?,?,?,?,?,?)",
               ("halted", "m", "failed", "failed", json.dumps({"model": "football_v5"}), json.dumps(checkpoint)))
    response = client.post("/api/jobs/halted/retry").json()
    assert response["job_id"] == "halted" and response["resumed_from"] == checkpoint
    assert db.one("SELECT status FROM jobs WHERE id='halted'")["status"] == "queued"


def test_kits_are_learned_and_keep_the_upload_letters() -> None:
    import numpy as np
    from matchvision.product.analysis import cluster_kits
    rng = np.random.default_rng(0)
    white = [np.array([235, 235, 235]) + rng.normal(0, 6, 3) for _ in range(40)]
    orange = [np.array([240, 140, 30]) + rng.normal(0, 6, 3) for _ in range(40)]
    black = [np.array([25, 25, 30]) + rng.normal(0, 4, 3) for _ in range(6)]
    kits = cluster_kits(white + orange + black, {"A": np.array([250., 250, 250]), "B": np.array([255., 120, 0])})
    assert kits is not None and kits["teams"]["A"][2] > 200 and kits["teams"]["B"][2] < 80
    assert kits["other"] is not None and max(kits["other"]) < 60
    swapped = cluster_kits(white + orange, {"A": np.array([255., 120, 0]), "B": np.array([250., 250, 250])})
    assert swapped["teams"]["A"][2] < 80


def test_kits_are_not_trusted_when_one_colour_dominates() -> None:
    import numpy as np
    from matchvision.product.analysis import cluster_kits
    same = [np.array([200., 30, 30])] * 60
    assert cluster_kits(same, {"A": np.array([255., 0, 0]), "B": np.array([0., 0, 255])}) is None


def test_referee_needs_repeated_evidence() -> None:
    from matchvision.product.analysis import RefereeEvidence
    evidence = RefereeEvidence()
    assert evidence.update(7, True) is False
    assert evidence.update(7, True) is True
    for _ in range(6):
        evidence.update(8, False)
    assert evidence.update(8, True) is False


def test_ball_gaps_are_filled_inside_live_play_only() -> None:
    from matchvision.product.ball_fill import fill_ball_gaps
    def row(t, status="missing", x=None, play="live"):
        return {"time_seconds": t, "ball_status": status, "ball_x": x, "ball_y": None if x is None else 10.0,
                "play_state": play, "possession_reason": None}
    rows = [row(0, "observed", 0.0), row(.5), row(1), row(1.5, "observed", 30.0), row(2),
            row(3, play="non_play"), row(3.5), row(9)]
    fill_ball_gaps(rows, hold=.6)
    assert [r["ball_status"] for r in rows] == ["observed", "estimated", "estimated", "observed", "estimated",
                                                "missing", "missing", "missing"]
    assert rows[1]["ball_x"] == 10.0 and rows[2]["ball_x"] == 20.0 and rows[4]["ball_x"] == 30.0
    long_gap = [row(0, "observed", 0.0), row(2), row(5, "observed", 50.0)]
    fill_ball_gaps(long_gap)
    assert long_gap[1]["ball_status"] == "missing"


def test_user_kit_colour_is_kept_unless_clearly_wrong() -> None:
    from matchvision.product.worker import kept_color
    assert kept_color("#dcecdc", "#a9c7d3") == "#dcecdc"
    assert kept_color("#e11d48", "#a9c7d3") == "#ebebeb"


def test_referee_verdict_holds_on_samples_without_a_check() -> None:
    from matchvision.product.analysis import RefereeEvidence
    evidence = RefereeEvidence()
    evidence.update(3, True)
    assert evidence.update(3, True) is True
    assert evidence.update(3, None) is True  # no check ran: keep the verdict
    assert evidence.update(4, None) is False


def test_third_kit_belongs_to_neither_team() -> None:
    import numpy as np
    from matchvision.product.analysis import learned_team
    frame = np.zeros((200, 100, 3), np.uint8)
    frame[:, :] = (20, 20, 20)  # a black shirt (BGR)
    kits = {"A": np.array([210., 40, 45]), "B": np.array([235., 235, 235])}
    assert learned_team(frame, (10, 10, 90, 190), kits, np.array([25., 25, 25])) is None


def test_a_kit_that_is_really_grass_is_rejected() -> None:
    import numpy as np
    from matchvision.product.analysis import cluster_kits
    rng = np.random.default_rng(1)
    grassy = [np.array([100, 120, 95]) + rng.normal(0, 5, 3) for _ in range(40)]
    yellow = [np.array([190, 185, 100]) + rng.normal(0, 5, 3) for _ in range(40)]
    users = {"A": np.array([235., 235, 235]), "B": np.array([240., 215, 75])}
    assert cluster_kits(grassy + yellow, users, grass=np.array([95., 125, 90])) is None
    assert cluster_kits(grassy + yellow, users) is not None


def test_shirt_sized_ball_on_a_chest_is_rejected() -> None:
    from matchvision.product.analysis import looks_like_player_shirt
    player = {"box": (100, 100, 140, 200), "confidence": .9}
    shirt = {"x": 120, "y": 130, "box": (100, 110, 140, 150), "confidence": .7}
    small_ball = {"x": 120, "y": 130, "box": (115, 125, 125, 135), "confidence": .7}
    at_feet = {"x": 120, "y": 195, "box": (100, 175, 140, 215), "confidence": .7}
    assert looks_like_player_shirt(shirt, [player])
    assert not looks_like_player_shirt(small_ball, [player])
    assert not looks_like_player_shirt(at_feet, [player])
