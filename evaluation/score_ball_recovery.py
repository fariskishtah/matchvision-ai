"""Compare persisted ball observations with manually checked pixel locations."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sqlite3


def score(connection: sqlite3.Connection, labels: dict, run: str) -> dict:
    row = connection.execute(
        "SELECT j.params, m.width FROM jobs j JOIN matches m ON m.id=j.match_id "
        "WHERE j.id=? AND j.status='completed'", (run,),
    ).fetchone()
    if row is None:
        raise ValueError(f"Missing completed run {run}")
    params, width = json.loads(row[0]), row[1]
    scale = min(width, params.get("max_width", width)) / labels["native_size"][0]
    frames = dict(
        (number, (state, x, y, possession)) for number, state, x, y, possession in connection.execute(
            "SELECT frame_number,ball_status,ball_x,ball_y,possession FROM analysis_frames WHERE job_id=?", (run,),
        )
    )
    result = {"frames": len(frames), "observed": 0, "visible_hits": 0, "visible_labels": len(labels["visible"]),
              "distractor_hits": 0, "labeled_distractors": len(labels["distractors"]), "unknown_possession": 0}
    result["observed"] = sum(row[0] == "observed" for row in frames.values())
    result["unknown_possession"] = sum(row[3] == "unknown" for row in frames.values())
    for group, metric in (("visible", "visible_hits"), ("distractors", "distractor_hits")):
        for frame, reference in labels[group].items():
            if int(frame) not in frames:
                raise ValueError(f"Run {run} did not sample labeled frame {frame}")
            status, x, y, _ = frames[int(frame)]
            if status == "observed" and x is not None and y is not None:
                result[metric] += math.dist((x / scale, y / scale), reference) <= labels["tolerance_px"]
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("clip")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    refs = json.loads(Path(__file__).with_name("ball_recovery_reference.json").read_text())
    with sqlite3.connect(args.database) as db:
        for run in args.runs:
            print(run, json.dumps(score(db, refs[args.clip], run)))
