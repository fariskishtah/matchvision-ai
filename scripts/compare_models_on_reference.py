"""Offline model comparison on a reviewed clip, without touching the app database.

Usage:
    uv run python scripts/compare_models_on_reference.py VIDEO REFERENCE.json --model football_v5
        [--player-model generic_coco] [--player-image-size 800] --params-from-job JOB_ID [--out FILE] [--device mps]

Runs the full analysis pipeline with the same parameters as an existing job but a
different detector, then reports the possession headline, coverage and agreement
with the reviewed labels (same rules as evaluate_broadcast_possession.py), plus
player-box and ON BALL counts. Nothing is written to the app's data directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

from matchvision.product import db
from matchvision.product.analysis import analyze_match
from matchvision.product.possession import possession_headline, possession_intervals, timeline_state


def agreement(rows: list[dict], labels: list[dict]) -> dict:
    teams = ("A", "B")
    table = []
    for label in labels:
        frame = min(rows, key=lambda row: abs(row["time_seconds"] - label["time_seconds"]))
        table.append((label["time_seconds"], label["state"], timeline_state(frame)))
    controlled = [r for r in table if r[1] in teams]
    named = [r for r in controlled if r[2] in teams]
    correct = [r for r in named if r[1] == r[2]]
    return {"samples": len(table), "reviewer_team_control_samples": len(controlled),
            "model_named_team_on_those": len(named), "correct_team": len(correct),
            "accuracy_where_model_named_team": round(len(correct) / len(named), 3) if named else None,
            "coverage_of_reviewer_control": round(len(named) / len(controlled), 3) if controlled else None,
            "false_team_assignments": [r[0] for r in named if r[1] != r[2]],
            "team_assigned_when_reviewer_saw_no_control": [r[0] for r in table if r[2] in teams and r[1] not in teams],
            "rows": table}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--model", required=True, help="ball (primary) detector")
    parser.add_argument("--player-model", help="separate player detector; defaults to the job's setting")
    parser.add_argument("--player-image-size", type=int)
    parser.add_argument("--params-from-job", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    job = db.one("SELECT j.params, m.color_a, m.color_b, m.fps FROM jobs j JOIN matches m ON m.id=j.match_id WHERE j.id=?",
                 (args.params_from_job,))
    params = {**json.loads(job["params"]), "model": args.model, "device": args.device}
    if args.player_model:
        params["player_model"] = args.player_model
    if args.player_image_size:
        params["player_image_size"] = args.player_image_size
    rows: list[dict] = []
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as scratch:
        result = analyze_match(args.video, Path(scratch), params, (job["color_a"], job["color_b"]),
                               lambda batch, processed, total, checkpoint=None: rows.extend(batch), lambda: False)
    elapsed = time.monotonic() - started
    stride_seconds = params["frame_stride"] / job["fps"]
    headline = possession_headline(possession_intervals(rows, rows[-1]["time_seconds"] + stride_seconds, stride_seconds))
    reference = json.loads(args.reference.read_text())
    report = {
        "model": args.model, "player_model": params.get("player_model") or args.model, "video": str(args.video), "params_from_job": args.params_from_job,
        "elapsed_seconds": round(elapsed, 1), "sampled_frames": len(rows),
        "mean_player_boxes": round(sum(len(r["players"]) for r in rows) / len(rows), 2),
        "frames_without_players": sum(1 for r in rows if not r["players"]),
        "ball_observed_frames": sum(1 for r in rows if r["ball_status"] == "observed"),
        "on_ball_frames": sum(1 for r in rows if r.get("controller_track") is not None),
        "number_reader": result.get("number_reader"),
        "headline": {k: headline[k] for k in ("status", "percent", "control_coverage", "seconds")},
        "reference": agreement(rows, reference["labels"]),
    }
    print(json.dumps({k: v for k, v in report.items() if k != "reference"} | {"reference": {k: v for k, v in report["reference"].items() if k != "rows"}}, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
