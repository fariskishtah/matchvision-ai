"""Single native inference worker with persistent SQLite jobs and cancellation."""
from __future__ import annotations

import fcntl
import json
import logging
from pathlib import Path
import time

from .analysis import AnalysisCancelled, analyze_match
from .db import DATA_DIR, connect, claim_job, init_db, one, new_id
from .video import make_browser_video


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("matchvision.worker")


def process_job(job: dict) -> None:
    match = one("SELECT * FROM matches WHERE id=?", (job["match_id"],))
    if match is None:
        return
    params = json.loads(job["params"])
    output_dir = DATA_DIR / "matches" / match["id"] / "runs" / job["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    with connect() as db:
        db.execute("UPDATE jobs SET stage='preparing_video' WHERE id=?", (job["id"],))
        db.execute("DELETE FROM analysis_frames WHERE job_id=?", (job["id"],))
    browser_path = DATA_DIR / "matches" / match["id"] / "original.mp4"
    try:
        if not browser_path.is_file():
            temporary_video = browser_path.with_name("original.preparing.mp4")
            try:
                make_browser_video(Path(match["original_path"]), temporary_video)
                temporary_video.replace(browser_path)
            finally:
                temporary_video.unlink(missing_ok=True)
        with connect() as db:
            db.execute("INSERT INTO artifacts(id,match_id,job_id,kind,path) VALUES (?,?,?,?,?)",
                       (new_id(), match["id"], job["id"], "original", str(browser_path)))
            db.execute("UPDATE jobs SET stage='detecting_and_tracking' WHERE id=?", (job["id"],))

        last_check = 0.0
        is_cancelled = False

        def cancelled() -> bool:
            nonlocal last_check, is_cancelled
            now = time.monotonic()
            if now - last_check > 0.5:
                current = one("SELECT cancel_requested FROM jobs WHERE id=?", (job["id"],))
                is_cancelled = not current or bool(current["cancel_requested"])
                last_check = now
            return is_cancelled

        def progress(rows: list[dict], processed: int, total: int) -> None:
            with connect() as db:
                db.executemany("INSERT INTO analysis_frames(match_id,job_id,frame_number,time_seconds,"
                               "ball_status,ball_x,ball_y,ball_confidence,ball_source,ball_candidate_count,"
                               "ball_rejection_reason,possession,possession_reason,players_json) "
                               "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                               [(match["id"], job["id"], row["frame_number"], row["time_seconds"],
                                 row["ball_status"], row["ball_x"], row["ball_y"], row["ball_confidence"],
                                 row["ball_source"], row["ball_candidate_count"], row["ball_rejection_reason"],
                                 row["possession"], row["possession_reason"], json.dumps(row["players"]))
                                for row in rows])
                db.execute("UPDATE jobs SET processed_frames=?, total_frames=?, progress=?, stage=? WHERE id=?",
                           (processed, total, min(0.94, processed / total * 0.94),
                            "detecting_and_tracking", job["id"]))

        report = analyze_match(Path(match["original_path"]), output_dir, params,
                               (match["color_a"], match["color_b"]), progress, cancelled)
        with connect() as db:
            db.execute("INSERT INTO artifacts(id,match_id,job_id,kind,path) VALUES (?,?,?,?,?)",
                       (new_id(), match["id"], job["id"], "annotated", report["annotated_path"]))
            db.execute("UPDATE jobs SET status='completed', stage='completed', progress=1, "
                       "processed_frames=?, warnings=?, finished_at=CURRENT_TIMESTAMP WHERE id=?",
                       (report["processed_frames"], json.dumps(report["limitations"]), job["id"]))
        log.info("completed job %s: %s", job["id"], report)
    except AnalysisCancelled:
        with connect() as db:
            db.execute("UPDATE jobs SET status='cancelled', stage='cancelled', "
                       "finished_at=CURRENT_TIMESTAMP WHERE id=?", (job["id"],))
        log.info("cancelled job %s", job["id"])
    except Exception as exc:
        log.exception("job %s failed", job["id"])
        with connect() as db:
            db.execute("UPDATE jobs SET status='failed', stage='failed', error=?, "
                       "finished_at=CURRENT_TIMESTAMP WHERE id=?", (str(exc)[:1000], job["id"]))


def run_forever() -> None:
    init_db()
    lock_path = DATA_DIR / "worker.lock"
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit("Another MatchVision worker is already running") from exc
        with connect() as db:
            db.execute("UPDATE jobs SET status='queued', stage='recovering_after_restart' "
                       "WHERE status='running' AND cancel_requested=0")
            db.execute("UPDATE jobs SET status='cancelled', stage='cancelled' "
                       "WHERE status='running' AND cancel_requested=1")
        log.info("single inference worker ready")
        while True:
            job = claim_job()
            if job:
                process_job(job)
            else:
                time.sleep(0.5)


if __name__ == "__main__":
    run_forever()
