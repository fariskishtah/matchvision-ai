"""Summarize a finished MatchVision run for review: evidence counts and replay timestamps.

Usage:
    uv run python scripts/broadcast_clip_report.py MATCH_ID [MATCH_ID ...] [--api http://127.0.0.1:8765] [--json-out FILE]

For each match it reads the latest run through the API and reports: the possession
headline and coverage, observed/predicted/absent ball frames, frames where the
ball box would be labelled distant, confirmed shirt numbers per track, the largest
number of ON BALL players in one frame (must be at most 1), ON BALL changes,
shot candidates, and the first timestamps worth replaying for each check.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json

import httpx

DISTANT_FRACTION, DISTANT_CONFIDENCE = .009, .3  # same thresholds as overlay.ball_label
WINDOW = 170


def frames_for(client: httpx.Client, match_id: str, duration: float) -> list[dict]:
    frames, start = [], 0.0
    while start < duration:
        end = min(duration, start + WINDOW)
        response = client.get(f"/api/matches/{match_id}/frames", params={"start": start, "end": end})
        response.raise_for_status()
        frames.extend(f for f in response.json()["frames"] if not frames or f["frame_number"] > frames[-1]["frame_number"])
        start = end
    return frames


def report(client: httpx.Client, match_id: str) -> dict:
    analysis = client.get(f"/api/matches/{match_id}/analysis").raise_for_status().json()
    match = analysis["match"]
    width = match["width"]
    frames = frames_for(client, match_id, match["duration"])
    ball = Counter(f["ball_status"] for f in frames)
    distant = [f for f in frames if f["ball_status"] == "observed" and f.get("ball_size") is not None
               and (f["ball_size"] < width * DISTANT_FRACTION or (f["ball_confidence"] or 0) < DISTANT_CONFIDENCE)]
    close = [f for f in frames if f["ball_status"] == "observed" and (f.get("ball_size") or 0) >= width * .02]
    predicted = [f for f in frames if f["ball_status"] == "predicted"]

    numbers: dict[int, int] = {}
    number_frames = []
    for f in frames:
        for p in f["players"]:
            if p.get("number"):
                numbers[p["track_id"]] = p["number"]
                number_frames.append((f["time_seconds"], p["track_id"], p["number"], p.get("number_source")))

    on_ball_max = max((sum(1 for p in f["players"] if p["track_id"] == f.get("controller_track")) for f in frames), default=0)
    changes, previous = [], None
    for f in frames:
        current = f.get("controller_track")
        if current is not None and previous is not None and current != previous:
            player = next((p for p in f["players"] if p["track_id"] == current), {})
            changes.append({"time": f["time_seconds"], "from_track": previous, "to_track": current,
                            "team": player.get("team"), "number": player.get("number")})
        if current is not None:
            previous = current
        if f.get("play_state") == "non_play" or f["possession_reason"] == "camera_cut":
            previous = None
    team_changes = [c for i, c in enumerate(changes) if i and c["team"] and c["team"] != changes[i - 1]["team"]]

    def first_times(rows, key=lambda f: f["time_seconds"], n=5):
        out, last = [], -10.0
        for row in rows:
            t = key(row)
            if t - last >= 5:
                out.append(round(t, 2))
                last = t
            if len(out) >= n:
                break
        return out

    headline = analysis["summary"].get("possession_headline") or {}
    candidates = analysis.get("shot_candidates", [])
    return {
        "match_id": match_id, "title": match["title"], "duration": match["duration"],
        "link": f"{client.base_url}/#/match/{match_id}/Studio",
        "run": (analysis.get("analysis_run") or {}).get("id"),
        "sampled_frames": len(frames), "non_play_frames": sum(1 for f in frames if f.get("play_state") == "non_play"),
        "ball": dict(ball), "ball_distant_frames": len(distant), "ball_close_frames": len(close),
        "possession": {"status": headline.get("status"), "percent": headline.get("percent"),
                       "control_coverage": headline.get("control_coverage"), "seconds": headline.get("seconds")},
        "confirmed_numbers": {str(k): v for k, v in sorted(numbers.items())},
        "number_frames": len(number_frames),
        "max_on_ball_players_in_a_frame": on_ball_max,
        "on_ball_changes": len(changes), "on_ball_team_changes": len(team_changes),
        "shot_candidates": [{k: c.get(k) for k in ("start", "end", "team", "track_id", "number", "classification",
                                                     "replay_at", "status")} for c in candidates],
        "replay": {
            "distant_ball": first_times(distant),
            "close_ball": first_times(close),
            "predicted_ball": first_times(predicted),
            "shirt_number": first_times(number_frames, key=lambda r: r[0]),
            "shirt_number_detail": number_frames[:3],
            "on_ball_team_change": first_times(team_changes, key=lambda c: c["time"]),
            "shot_candidates": [round(c["start"], 2) for c in candidates],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("match_ids", nargs="+")
    parser.add_argument("--api", default="http://127.0.0.1:8765")
    parser.add_argument("--json-out")
    args = parser.parse_args()
    with httpx.Client(base_url=args.api, timeout=120) as client:
        reports = [report(client, match_id) for match_id in args.match_ids]
    print(json.dumps(reports, indent=1))
    if args.json_out:
        with open(args.json_out, "w") as handle:
            json.dump(reports, handle, indent=2)


if __name__ == "__main__":
    main()
