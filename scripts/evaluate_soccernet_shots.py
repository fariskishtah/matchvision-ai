"""Score MatchVision shot cues against SoccerNet Labels-v2 on the analyzed excerpt."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

SHOT_LABELS = {"Goal", "Shots on target", "Shots off target"}


def reference_shots(labels: dict, half: int, start: float, end: float) -> list[dict]:
    shots = []
    for annotation in labels["annotations"]:
        if annotation["gameTime"].split()[0] != str(half) or annotation["label"] not in SHOT_LABELS:
            continue
        if annotation.get("visibility") != "visible":
            continue
        at = int(annotation["position"]) / 1000
        if start <= at < end:
            shots.append({"at": at, "label": annotation["label"], "team": annotation.get("team")})

    # The same strike can have a shot label and a goal label as the ball crosses the line.
    unique = []
    for shot in sorted(shots, key=lambda item: item["at"]):
        if (unique and shot["label"] == "Goal" and unique[-1]["label"] == "Shots on target"
                and shot["team"] == unique[-1]["team"] and shot["at"] - unique[-1]["at"] <= 2):
            unique[-1]["label"] = "Goal"
        else:
            unique.append(shot)
    return unique


def score(cues: list[dict], shots: list[dict], offset: float, tolerance: float) -> dict:
    remaining = iter(shots)
    target = next(remaining, None)
    matched, missed, unmatched = [], [], []
    for cue in sorted(cues, key=lambda item: item["start"]):
        at = offset + cue["start"]
        while target is not None and target["at"] < at - tolerance:
            missed.append(target)
            target = next(remaining, None)
        if target is not None and target["at"] <= at + tolerance:
            matched.append({"cue": cue, "reference": target, "offset_seconds": round(at - target["at"], 3)})
            target = next(remaining, None)
        else:
            unmatched.append(cue)
    if target is not None:
        missed.append(target)
        missed.extend(remaining)
    return {"reference_shots": len(shots), "cues": len(cues), "matched": matched,
            "missed": missed, "unmatched": unmatched,
            "precision_vs_labels": len(matched) / len(cues) if cues else None,
            "recall_vs_labels": len(matched) / len(shots) if shots else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match_id")
    parser.add_argument("labels", type=Path)
    parser.add_argument("--half", required=True, type=int, choices=(1, 2))
    parser.add_argument("--offset", type=float, default=0, help="Source time at clip start, in seconds")
    parser.add_argument("--tolerance", type=float, default=2, help="Allowed time difference, in seconds")
    parser.add_argument("--api", default="http://127.0.0.1:8765")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if not 0 <= args.offset or not 0 < args.tolerance:
        parser.error("offset must be nonnegative and tolerance must be positive")

    report = httpx.get(f"{args.api}/api/matches/{args.match_id}/analysis", timeout=180).raise_for_status().json()
    run = report.get("analysis_run")
    if not run or report["shot_detection_status"] != "review_required":
        parser.error("this match needs a completed analysis run with shot cues enabled")
    params = run["params"]
    start = args.offset + params["start_seconds"]
    end = args.offset + params["end_seconds"]
    shots = reference_shots(json.loads(args.labels.read_text()), args.half, start, end)
    cues = [{key: cue.get(key) for key in ("start", "end", "team", "classification", "evidence")}
            for cue in report["shot_candidates"] if cue.get("classification") == "possible_shot"]
    result = {"match_id": args.match_id, "run_id": run["id"], "title": report["match"]["title"],
              "half": args.half, "source_interval_seconds": [start, end], "tolerance_seconds": args.tolerance,
              **score(cues, shots, args.offset, args.tolerance)}
    output = json.dumps(result, indent=2)
    if args.json_out:
        args.json_out.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
