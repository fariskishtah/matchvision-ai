"""Score tracked output against the held-out centers from the licensed aerial clip."""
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
    options = parser.parse_args()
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


if __name__ == "__main__":
    main()
