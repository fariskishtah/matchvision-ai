"""Single native inference worker with persistent SQLite jobs and cancellation."""
from __future__ import annotations

import fcntl
import json
import logging
from pathlib import Path
import resource
import sys
import time

from .analysis import AnalysisCancelled, analyze_match
from .ball_track import PossessionReplay, track_ball
from .db import DATA_DIR, connect, claim_job, init_db, one, new_id
from .video import make_browser_video


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("matchvision.worker")


def kept_color(chosen: str, learned: str, far: float = 110) -> str:
    rgb = lambda c: [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    distance = sum((a - b) ** 2 for a, b in zip(rgb(chosen), rgb(learned))) ** .5
    return display_color(learned) if distance > far else chosen


def display_color(hex_color: str) -> str:
    """Broadcast kits look dull on video. Lift brightness and saturation so markers stay readable."""
    import colorsys
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    s = 0 if s < .3 else min(1, s * 1.6)
    v = max(v, .92 if s == 0 else .85)
    return "#" + "".join(f"{round(c * 255):02x}" for c in colorsys.hsv_to_rgb(h, s, v))


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes and Linux reports kilobytes.
    return round(peak / 1024**2 if sys.platform == "darwin" else peak / 1024, 1)


def process_job(job: dict) -> None:
    match = one("SELECT * FROM matches WHERE id=?", (job["match_id"],))
    if match is None:
        return
    params = json.loads(job["params"])
    output_dir = DATA_DIR / "matches" / match["id"] / "runs" / job["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = json.loads(job["checkpoint"]) if job.get("checkpoint") else None
    with connect() as db:
        db.execute("UPDATE jobs SET stage=? WHERE id=?",
                   ("resuming_from_checkpoint" if checkpoint else "preparing_video", job["id"]))
        if checkpoint:
            # Rows after the last finished segment belong to an incomplete segment.
            db.execute("DELETE FROM analysis_frames WHERE job_id=? AND frame_number>=?",
                       (job["id"], checkpoint["next_frame"]))
            db.execute("UPDATE jobs SET resume_count=resume_count+1 WHERE id=?", (job["id"],))
        else:
            db.execute("DELETE FROM analysis_frames WHERE job_id=?", (job["id"],))
    browser_path = DATA_DIR / "matches" / match["id"] / "original.mp4"
    session_start = time.monotonic()
    prior_elapsed = float(job.get("elapsed_seconds") or 0)
    first_processed = int((checkpoint or {}).get("processed", 0))
    try:
        if not browser_path.is_file():
            temporary_video = browser_path.with_name("original.preparing.mp4")
            try:
                make_browser_video(Path(match["original_path"]), temporary_video)
                temporary_video.replace(browser_path)
            finally:
                temporary_video.unlink(missing_ok=True)
        with connect() as db:
            if not db.execute("SELECT 1 FROM artifacts WHERE job_id=? AND kind='original'", (job["id"],)).fetchone():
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

        def progress(rows: list[dict], processed: int, total: int, checkpoint: dict | None = None) -> None:
            session = time.monotonic() - session_start
            rate = (processed - first_processed) / session if session > 0 else None
            eta = (total - processed) / rate if rate else None
            with connect() as db:
                db.executemany("INSERT INTO analysis_frames(match_id,job_id,frame_number,time_seconds,"
                               "ball_status,ball_x,ball_y,ball_confidence,ball_source,ball_candidate_count,"
                               "ball_rejection_reason,possession,possession_reason,players_json,"
                               "ball_size,controller_track,play_state,ball_candidates_json) "
                               "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                               [(match["id"], job["id"], row["frame_number"], row["time_seconds"],
                                 row["ball_status"], row["ball_x"], row["ball_y"], row["ball_confidence"],
                                 row["ball_source"], row["ball_candidate_count"], row["ball_rejection_reason"],
                                 row["possession"], row["possession_reason"], json.dumps(row["players"]),
                                 row["ball_size"], row["controller_track"], row["play_state"],
                                 json.dumps(row["ball_candidates"]) if row.get("ball_candidates") is not None else None)
                                for row in rows])
                db.execute("UPDATE jobs SET processed_frames=?, total_frames=?, progress=?, stage=?, "
                           "eta_seconds=?, frames_per_second=?, peak_rss_mb=?, elapsed_seconds=?, "
                           "checkpoint=COALESCE(?, checkpoint) WHERE id=?",
                           (processed, total, min(0.94, processed / total * 0.94), "detecting_and_tracking",
                            eta, rate, peak_rss_mb(), prior_elapsed + session,
                            json.dumps(checkpoint) if checkpoint else None, job["id"]))

        report = analyze_match(Path(match["original_path"]), output_dir, params,
                               (match["color_a"], match["color_b"]), progress, cancelled, checkpoint)
        with connect() as db:
            db.execute("UPDATE jobs SET stage='tracking_ball' WHERE id=?", (job["id"],))
        retrack_job(job["id"], params, report.get("frame_size") or video_size(Path(match["original_path"]), params))
        with connect() as db:
            kits = report.get("kit_colors") or {}
            if kits.get("learned"):
                # Keep a colour the user picked unless the video shows a clearly different kit.
                db.execute("UPDATE matches SET color_a=?, color_b=? WHERE id=?",
                           (kept_color(match["color_a"], kits["A"]), kept_color(match["color_b"], kits["B"]), match["id"]))
            db.execute("DELETE FROM artifacts WHERE job_id=? AND kind='annotated'", (job["id"],))
            db.execute("INSERT INTO artifacts(id,match_id,job_id,kind,path) VALUES (?,?,?,?,?)",
                       (new_id(), match["id"], job["id"], "annotated", report["annotated_path"]))
            db.execute("UPDATE jobs SET status='completed', stage='completed', progress=1, "
                       "processed_frames=?, warnings=?, eta_seconds=0, peak_rss_mb=?, elapsed_seconds=?, "
                       "finished_at=CURRENT_TIMESTAMP WHERE id=?",
                       (report["processed_frames"], json.dumps(report["limitations"]), peak_rss_mb(),
                        prior_elapsed + time.monotonic() - session_start, job["id"]))
        log.info("completed job %s: %s", job["id"], report)
    except AnalysisCancelled:
        with connect() as db:
            db.execute("UPDATE jobs SET status='cancelled', stage='cancelled', elapsed_seconds=?, "
                       "finished_at=CURRENT_TIMESTAMP WHERE id=?",
                       (prior_elapsed + time.monotonic() - session_start, job["id"]))
        log.info("cancelled job %s", job["id"])
    except Exception as exc:
        log.exception("job %s failed", job["id"])
        with connect() as db:
            db.execute("UPDATE jobs SET status='failed', stage='failed', error=?, elapsed_seconds=?, "
                       "finished_at=CURRENT_TIMESTAMP WHERE id=?",
                       (str(exc)[:1000], prior_elapsed + time.monotonic() - session_start, job["id"]))


def video_size(path: Path, params: dict) -> list[int]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if w > params["max_width"]:
        w, h = params["max_width"], h * params["max_width"] / w
    return [int(round(w)), int(round(h))]


RETRACK_COLUMNS = ("id,frame_number,time_seconds,ball_status,ball_x,ball_y,ball_confidence,ball_source,ball_size,"
                   "ball_rejection_reason,possession,possession_reason,controller_track,play_state")
BALL_FIELDS = ("ball_status", "ball_x", "ball_y", "ball_confidence", "ball_source", "ball_size", "ball_rejection_reason")


def retrack_job(job_id: str, params: dict, frame_size: list[int]) -> None:
    """Choose the ball again with hindsight over each whole live stretch, then replay possession.
    Jobs analysed without stored candidates (before pipeline 10) are left untouched."""
    width, height = frame_size
    with connect() as db:
        rows = [dict(r) for r in db.execute(f"SELECT {RETRACK_COLUMNS},ball_candidates_json FROM analysis_frames "
                                            "WHERE job_id=? ORDER BY frame_number", (job_id,))]
    if not any(r["ball_candidates_json"] is not None for r in rows):
        return
    for row in rows:
        raw = row.pop("ball_candidates_json")
        if raw is not None:
            row["ball_candidates"] = json.loads(raw)
    track_ball(rows, width, height)
    replay = PossessionReplay(width, height, params)
    page = 2000
    for start in range(0, len(rows), page):
        chunk = rows[start:start + page]
        with connect() as db:
            players = dict(db.execute(f"SELECT id, players_json FROM analysis_frames WHERE job_id=? AND id IN "
                                      f"({','.join('?' * len(chunk))})", (job_id, *[r["id"] for r in chunk])).fetchall())
        for row in chunk:
            row["players"] = json.loads(players[row["id"]])
            replay.step(row)
            del row["players"]
        with connect() as db:
            db.executemany("UPDATE analysis_frames SET ball_status=?, ball_x=?, ball_y=?, ball_confidence=?, ball_source=?, "
                           "ball_size=?, ball_rejection_reason=?, possession=?, possession_reason=?, controller_track=? WHERE id=?",
                           [(*[r.get(f) for f in BALL_FIELDS], r["possession"], r["possession_reason"],
                             r["controller_track"], r["id"]) for r in chunk])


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
