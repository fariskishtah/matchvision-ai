"""Read-only possession audit. Run with PYTHONPATH=src and optionally --reference-dir PATH."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from matchvision.product.db import DB_PATH, POSSESSION_REVIEWS_SQL
from matchvision.product.possession import TEAM_STATES, carried_intervals, possession_headline, possession_intervals


def compare(labels: list[dict], intervals: list[dict]) -> dict:
    """Score raw control and estimated team time independently at the labelled video times."""
    carried = carried_intervals(intervals)
    counts = Counter()
    for label in labels:
        at, team = label["time_seconds"], label["state"]
        interval = next((i for i in intervals if i["start"] <= at < i["end"]), None)
        if not interval:
            counts["out_of_range"] += 1
            continue
        counts["samples"] += 1
        known = team in TEAM_STATES
        counts["clear_control"] += int(known)
        estimate = next((i["team"] for i in carried if i["start"] <= at < i["end"]), None)
        for mode, found in (("direct", interval["state"]), ("estimate", estimate)):
            if found in TEAM_STATES:
                counts[mode + ("_named" if known else "_unconfirmed")] += 1
                if known:
                    counts[mode + "_correct"] += int(found == team)
    return dict(counts)


def audit(db: sqlite3.Connection, match: sqlite3.Row, labels: list[dict]) -> dict:
    run = db.execute("SELECT * FROM jobs WHERE match_id=? AND status='completed' "
                     "ORDER BY finished_at DESC, rowid DESC LIMIT 1", (match["id"],)).fetchone()
    if run is None:
        return {"match": match["title"], "status": "no completed analysis"}
    params = json.loads(run["params"])
    rows = [dict(row) for row in db.execute(
        "SELECT time_seconds,play_state,possession,possession_reason FROM analysis_frames "
        "WHERE job_id=? ORDER BY frame_number", (run["id"],))]
    edits = [json.loads(r["new_value"]) for r in db.execute(POSSESSION_REVIEWS_SQL, (match["id"],))
             if r["review_status"] == "enabled"]
    span = dict(start_seconds=params.get("start_seconds"), end_seconds=params.get("end_seconds", match["duration"]),
                sample_seconds=params.get("frame_stride", 1) / match["fps"])
    raw = possession_intervals(rows, **span)
    report = {"match": match["title"], "job": run["id"], "pipeline": params.get("pipeline_version"),
              "samples": len(rows), "model": possession_headline(raw)}
    if labels:
        report["reference"] = compare(labels, raw)
    if edits:
        report["with_reviews"] = possession_headline(possession_intervals(rows, **span, reviews=edits))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DB_PATH)
    parser.add_argument("--reference-dir", type=Path, help="Directory of *_grid.json control labels")
    parser.add_argument("--min-duration", type=float, default=0)
    args = parser.parse_args()
    labels = {}
    if args.reference_dir:
        for path in sorted(args.reference_dir.glob("*_grid.json")):
            ref = json.loads(path.read_text())
            labels.setdefault(ref["match_id"], []).extend(ref["labels"])
        if not labels:
            parser.error("No *_grid.json files found")
    with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        matches = db.execute("SELECT * FROM matches WHERE duration>=? ORDER BY duration,id", (args.min_duration,))
        reports = [audit(db, match, labels.get(match["id"], [])) for match in matches]
    print(json.dumps(reports, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
