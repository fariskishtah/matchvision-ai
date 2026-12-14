"""End-to-end interruption check on a real clip in a throwaway data directory.

Usage: uv run python scripts/check_resume.py VIDEO --data-dir DIR [--device mps] [--interrupt-after 150]

Uploads the clip through the API, starts analysis in the worker, requests a
cancellation part-way through, resumes with Retry and verifies that the final run
has every sampled frame exactly once and an annotated video of matching length.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--interrupt-after", type=int, default=150)
    parser.add_argument("--segment-samples", type=int, default=60)
    parser.add_argument("--color-a", default="#d74a52")
    parser.add_argument("--color-b", default="#e6e9ed")
    args = parser.parse_args()
    if args.data_dir.exists() and any(args.data_dir.iterdir()):
        sys.exit("Use an empty data directory")
    os.environ["MATCHVISION_DATA_DIR"] = str(args.data_dir.resolve())

    from fastapi.testclient import TestClient
    from matchvision.product import analysis, api, db, worker

    analysis.SEGMENT_SAMPLES = args.segment_samples
    with TestClient(api.app) as client, args.video.open("rb") as handle:
        created = client.post("/api/matches", data={"title": "Resume check", "match_type": "eleven_a_side",
                                                    "color_a": args.color_a, "color_b": args.color_b},
                              files={"file": (args.video.name, handle, "video/mp4")})
        created.raise_for_status()
        match_id = created.json()["match"]["id"]
        queued = client.post(f"/api/matches/{match_id}/analyze", json={"device": args.device})
        queued.raise_for_status()
        job_id = queued.json()["job_id"]

        started = time.monotonic()
        runner = threading.Thread(target=lambda: worker.process_job(db.claim_job()))
        runner.start()
        while runner.is_alive():
            row = db.one("SELECT processed_frames FROM jobs WHERE id=?", (job_id,))
            if row["processed_frames"] >= args.interrupt_after:
                client.post(f"/api/jobs/{job_id}/cancel")
                break
            time.sleep(.2)
        runner.join()
        interrupted = db.one("SELECT status,processed_frames,checkpoint FROM jobs WHERE id=?", (job_id,))
        kept = db.one("SELECT COUNT(*) AS n FROM analysis_frames WHERE job_id=?", (job_id,))["n"]

        retry = client.post(f"/api/jobs/{job_id}/retry").json()
        worker.process_job(db.claim_job())
        elapsed = time.monotonic() - started
        final = db.one("SELECT status,error,processed_frames,total_frames,resume_count,peak_rss_mb,"
                       "elapsed_seconds FROM jobs WHERE id=?", (job_id,))
        numbers = [row["frame_number"] for row in db.all_rows(
            "SELECT frame_number FROM analysis_frames WHERE job_id=? ORDER BY frame_number", (job_id,))]
        params = json.loads(db.one("SELECT params FROM jobs WHERE id=?", (job_id,))["params"])
        match = db.one("SELECT fps FROM matches WHERE id=?", (match_id,))
        stride = params["frame_stride"]
        expected = list(range(int(params["start_seconds"] * match["fps"]),
                              int(params["end_seconds"] * match["fps"]), stride))
        video = api._safe_artifact(match_id, "annotated", job_id)
        duration = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout)
        report = api.match_analysis(match_id)
        print(json.dumps({
            "match_id": match_id, "job_id": job_id,
            "interrupted": {**interrupted, "frames_kept": kept},
            "retry": retry, "final": final, "wall_seconds": round(elapsed, 1),
            "frames_unique_and_complete": numbers == expected,
            "frames": len(numbers), "expected_frames": len(expected),
            "annotated_video": str(video), "annotated_seconds": duration,
            "expected_video_seconds": round(len(expected) / (match["fps"] / stride), 3),
            "headline": report["summary"]["possession_headline"],
            "numbers_confirmed": sorted({(p["track_id"], p["number"]) for f in report["frames"]
                                         for p in f["players"] if p.get("number")}),
            "on_ball_frames": sum(f["controller_track"] is not None for f in report["frames"]),
            "shot_candidates": report["shot_candidates"],
        }, indent=2, default=str))


if __name__ == "__main__":
    main()
