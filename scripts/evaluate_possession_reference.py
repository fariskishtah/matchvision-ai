"""Compare exported MatchVision frame states with a small manual real-video reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis_json", type=Path, help="JSON exported from the same match")
    parser.add_argument("--reference", type=Path,
                        default=Path("evaluation/goal_play_reference.json"))
    args = parser.parse_args()
    analysis = json.loads(args.analysis_json.read_text())
    reference = json.loads(args.reference.read_text())
    frames = analysis["frames"]
    if not frames:
        raise SystemExit("Analysis has no frames")
    rows = []
    for label in reference["labels"]:
        frame = min(frames, key=lambda row: abs(row["time_seconds"] - label["time_seconds"]))
        if abs(frame["time_seconds"] - label["time_seconds"]) > .1:
            raise SystemExit(f"No sampled frame close to {label['time_seconds']} seconds")
        rows.append((label["time_seconds"], label["possession"], frame["original_possession"],
                     frame["possession"]))
    print("seconds  manual    model     reviewed")
    for seconds, manual, model, reviewed in rows:
        print(f"{seconds:7.1f}  {manual:8}  {model:8}  {reviewed}")
    print(f"model agreement: {sum(manual == model for _, manual, model, _ in rows)}/{len(rows)}")
    print(f"after review agreement: {sum(manual == reviewed for _, manual, _, reviewed in rows)}/{len(rows)}")
    print("This selected one-clip snapshot check is not independent possession accuracy.")


if __name__ == "__main__":
    main()
