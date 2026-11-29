"""Score tracked output against selected labeled airborne-camera player centers."""
import argparse
import json
import math
from pathlib import Path
import sqlite3


def matched_centers(predictions: list[tuple], reference: list[list], radius: float) -> int:
    """Maximum one-to-one matching within the pixel tolerance."""
    adjacency = [
        [j for j, truth in enumerate(reference) if math.dist(point, truth) <= radius]
        for point in predictions
    ]
    matched = {}

    def add(prediction, tried):
        for truth in adjacency[prediction]:
            if truth in tried:
                continue
            tried.add(truth)
            if truth not in matched or add(matched[truth], tried):
                matched[truth] = prediction
                return True
        return False

    return sum(add(i, set()) for i in range(len(predictions)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("run_id")
    parser.add_argument("--independent-wide", action="store_true")
    options = parser.parse_args()
    if options.independent_wide:
        score_independent_wide(options.database, options.run_id)
        return
    labels = json.loads(Path(__file__).with_name("aerial_player_centers.json").read_text())
    with sqlite3.connect(options.database) as db:
        true_positives = prediction_count = reference_count = 0
        for frame, reference in labels["held_out_frames_same_clip"].items():
            record = db.execute("SELECT players_json FROM analysis_frames WHERE job_id=? AND frame_number=?",
                                (options.run_id, int(frame))).fetchone()
            if record is None:
                parser.error(f"Frame {frame} is missing from this run")
            players = json.loads(record[0])
            centers = [((x1+x2)/2, (y1+y2)/2) for x1, y1, x2, y2 in (p["box"] for p in players)]
            centers = [p for p in centers if p[0] < 1024]
            found = matched_centers(centers, reference, labels["tolerance_px"])
            true_positives += found
            prediction_count += len(centers)
            reference_count += len(reference)
            print(f"Frame {frame}: {found} matched, {len(centers)} predicted, {len(reference)} labeled")
        print(f"Totals: {true_positives} matched, {prediction_count} predicted, {reference_count} labeled")


def score_independent_wide(database: Path, run_id: str) -> None:
    label = json.loads(Path(__file__).with_name("independent_wide_reference.json").read_text())
    with sqlite3.connect(database) as db:
        row = db.execute(
            "SELECT f.players_json,j.params,m.width,m.height FROM analysis_frames f "
            "JOIN jobs j ON f.job_id=j.id JOIN matches m ON j.match_id=m.id "
            "WHERE f.job_id=? AND f.frame_number=?", (run_id, label["source_frame"]),
        ).fetchone()
    if row is None:
        raise SystemExit(f"Source frame {label['source_frame']} not found in analysis")
    players, params, width, height = row
    scale = min(1, json.loads(params)["max_width"] / width)
    w, h = label["coordinate_space"]
    centers = [((x1 + x2) * w / (2 * int(width * scale)), (y1 + y2) * h / (2 * int(height * scale)))
               for x1, y1, x2, y2 in (player["box"] for player in json.loads(players))]
    found = matched_centers(centers, label["centers"], label["center_tolerance_px"])
    print(f"Selected frame: {found}/{len(label['centers'])} matched; {len(centers)} total boxes. Precision unscored.")


if __name__ == "__main__":
    main()
