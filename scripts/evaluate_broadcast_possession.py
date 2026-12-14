"""Compare a finished MatchVision run with a manually reviewed possession sample.

Usage:
    uv run python scripts/evaluate_broadcast_possession.py REFERENCE.json [--api http://127.0.0.1:8765]

REFERENCE.json:
    {"match_id": "...", "reviewer": "...", "method": "...",
     "labels": [{"time_seconds": 30.0, "state": "A", "note": "..."}, ...]}

Label states: A, B (a player clearly controls the ball), contested, free (ball
travelling or loose), unknown (reviewer cannot tell, or a non-play view). The
model's timeline state at the nearest sampled frame is compared. Accuracy is
measured only where both the reviewer and the model name a team; coverage is the
share of reviewer team-control samples where the model named any team.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("--api", default="http://127.0.0.1:8765")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    rows = []
    with httpx.Client(base_url=args.api, timeout=60) as client:
        for label in reference["labels"]:
            at = float(label["time_seconds"])
            response = client.get(f"/api/matches/{reference['match_id']}/frames",
                                  params={"start": max(0, at - 1), "end": at + 1})
            response.raise_for_status()
            frames = response.json()["frames"]
            if not frames:
                raise SystemExit(f"No sampled frame near {at} s")
            frame = min(frames, key=lambda row: abs(row["time_seconds"] - at))
            model = frame.get("timeline_state") or frame["possession"]
            controller = next((p for p in frame["players"] if p["track_id"] == frame.get("controller_track")), None)
            rows.append({"time_seconds": at, "manual": label["state"], "model": model,
                         "model_reason": frame["possession_reason"], "ball": frame["ball_status"],
                         "on_ball": controller and (f"#{controller['number']}" if controller.get("number")
                                                    else f"Track {controller['track_id']}"),
                         "note": label.get("note", "")})

    teams = ("A", "B")
    controlled = [r for r in rows if r["manual"] in teams]
    named = [r for r in controlled if r["model"] in teams]
    correct = [r for r in named if r["model"] == r["manual"]]
    false_team = [r for r in rows if r["model"] in teams and r["manual"] in teams and r["model"] != r["manual"]]
    team_when_none = [r for r in rows if r["model"] in teams and r["manual"] not in teams]
    summary = {
        "samples": len(rows), "reviewer_team_control_samples": len(controlled),
        "model_named_team_on_those": len(named), "correct_team": len(correct),
        "accuracy_where_model_named_team": round(len(correct) / len(named), 3) if named else None,
        "coverage_of_reviewer_control": round(len(named) / len(controlled), 3) if controlled else None,
        "false_team_assignments": [r["time_seconds"] for r in false_team],
        "team_assigned_when_reviewer_saw_no_control": [r["time_seconds"] for r in team_when_none],
        "unresolved_while_reviewer_saw_control": [r["time_seconds"] for r in controlled if r["model"] not in teams],
    }
    print(f"{'time':>7}  {'manual':9} {'model':9} {'ball':22} {'on ball':10} note")
    for r in rows:
        flag = " ✗" if r in false_team or r in team_when_none else ""
        print(f"{r['time_seconds']:7.1f}  {r['manual']:9} {r['model']:9} {r['ball']:22} {str(r['on_ball'] or '—'):10} {r['note']}{flag}")
    print(json.dumps(summary, indent=1))
    if args.json_out:
        args.json_out.write_text(json.dumps({"reference": str(args.reference), "summary": summary, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
