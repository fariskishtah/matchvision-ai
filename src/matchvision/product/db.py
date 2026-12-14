"""Small SQLite store. One connection per operation; WAL supports API and worker processes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("MATCHVISION_DATA_DIR", ROOT / "data/product")).resolve()
DB_PATH = DATA_DIR / "matchvision.sqlite3"


# Disabling a review appends a decision without modifying its original evidence.
POSSESSION_REVIEWS_SQL = """
    SELECT r.id, r.new_value, COALESCE((
        SELECT d.new_value FROM corrections d
        WHERE d.match_id=r.match_id AND d.target_type='possession_review_status'
          AND d.target_id=r.id ORDER BY d.created_at DESC, d.rowid DESC LIMIT 1
    ), 'enabled') AS review_status
    FROM corrections r WHERE r.match_id=? AND r.target_type='possession_segment'
    ORDER BY r.created_at,r.rowid
"""


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=30000")
    return connection


def init_db() -> None:
    with connect() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS matches (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, team_a TEXT NOT NULL, team_b TEXT NOT NULL,
            color_a TEXT NOT NULL, color_b TEXT NOT NULL, match_date TEXT,
            match_type TEXT NOT NULL DEFAULT 'unknown', competition TEXT,
            original_path TEXT NOT NULL, file_name TEXT NOT NULL, file_bytes INTEGER NOT NULL,
            duration REAL NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL, fps REAL NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
            status TEXT NOT NULL, stage TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0,
            processed_frames INTEGER NOT NULL DEFAULT 0, total_frames INTEGER NOT NULL DEFAULT 0,
            error TEXT, warnings TEXT NOT NULL DEFAULT '[]', params TEXT NOT NULL,
            attempt INTEGER NOT NULL DEFAULT 0, cancel_requested INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            started_at TEXT, finished_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at);
        CREATE TABLE IF NOT EXISTS analysis_frames (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
            job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
            frame_number INTEGER NOT NULL, time_seconds REAL NOT NULL,
            ball_status TEXT NOT NULL, ball_x REAL, ball_y REAL, ball_confidence REAL,
            possession TEXT NOT NULL, possession_reason TEXT NOT NULL,
            players_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_frames_match_time ON analysis_frames(match_id, time_seconds);
        CREATE TABLE IF NOT EXISTS events (
            id TEXT PRIMARY KEY, match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
            time_seconds REAL NOT NULL, kind TEXT NOT NULL, team TEXT,
            x REAL, y REAL, body_part TEXT, technique TEXT, xg REAL,
            source TEXT NOT NULL, status TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_events_match ON events(match_id, time_seconds);
        CREATE TABLE IF NOT EXISTS corrections (
            id TEXT PRIMARY KEY, match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
            target_type TEXT NOT NULL, target_id TEXT NOT NULL, field TEXT NOT NULL,
            previous_value TEXT, new_value TEXT NOT NULL, reason TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS artifacts (
            id TEXT PRIMARY KEY, match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
            job_id TEXT REFERENCES jobs(id) ON DELETE SET NULL, kind TEXT NOT NULL,
            path TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS pitch_calibrations (
            job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
            frame_number INTEGER NOT NULL,
            landmarks TEXT NOT NULL,
            PRIMARY KEY (job_id, frame_number)
        );
        CREATE TABLE IF NOT EXISTS studio_items (
            id TEXT PRIMARY KEY, match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
            kind TEXT NOT NULL CHECK(kind IN ('tag','drawing','clip','playlist')),
            payload TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_studio_match_kind ON studio_items(match_id, kind);
        INSERT OR IGNORE INTO schema_migrations(version) VALUES (1);
        """)
        db.execute("BEGIN IMMEDIATE")
        columns = {row[1] for row in db.execute("PRAGMA table_info(matches)")}
        if "match_type" not in columns:
            db.execute("ALTER TABLE matches ADD COLUMN match_type TEXT NOT NULL DEFAULT 'unknown'")
        if "competition" not in columns:
            db.execute("ALTER TABLE matches ADD COLUMN competition TEXT")
        db.execute("INSERT OR IGNORE INTO schema_migrations(version) VALUES (2)")
        frame_columns = {row[1] for row in db.execute("PRAGMA table_info(analysis_frames)")}
        for name, definition in (("ball_source", "TEXT"), ("ball_candidate_count", "INTEGER"),
                                 ("ball_rejection_reason", "TEXT")):
            if name not in frame_columns:
                db.execute(f"ALTER TABLE analysis_frames ADD COLUMN {name} {definition}")
        db.execute("INSERT OR IGNORE INTO schema_migrations(version) VALUES (3)")
        db.execute("INSERT OR IGNORE INTO schema_migrations(version) VALUES (4)")
        db.execute("INSERT OR IGNORE INTO schema_migrations(version) VALUES (5)")
        # 6: full-match runs need ball size, the on-ball track, live-play state,
        # resumable checkpoints, throughput and memory evidence.
        frame_columns = {row[1] for row in db.execute("PRAGMA table_info(analysis_frames)")}
        for name, definition in (("ball_size", "REAL"), ("controller_track", "INTEGER"),
                                 ("play_state", "TEXT NOT NULL DEFAULT 'live'")):
            if name not in frame_columns:
                db.execute(f"ALTER TABLE analysis_frames ADD COLUMN {name} {definition}")
        job_columns = {row[1] for row in db.execute("PRAGMA table_info(jobs)")}
        for name, definition in (("checkpoint", "TEXT"), ("eta_seconds", "REAL"),
                                 ("frames_per_second", "REAL"), ("peak_rss_mb", "REAL"),
                                 ("elapsed_seconds", "REAL NOT NULL DEFAULT 0"),
                                 ("resume_count", "INTEGER NOT NULL DEFAULT 0")):
            if name not in job_columns:
                db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {definition}")
        event_columns = {row[1] for row in db.execute("PRAGMA table_info(events)")}
        for name, definition in (("shooter_track", "INTEGER"), ("shooter_number", "INTEGER"),
                                 ("candidate_id", "TEXT"), ("run_id", "TEXT"), ("xg_source", "TEXT")):
            if name not in event_columns:
                db.execute(f"ALTER TABLE events ADD COLUMN {name} {definition}")
        db.execute("CREATE INDEX IF NOT EXISTS idx_frames_job_frame ON analysis_frames(job_id, frame_number)")
        db.execute("INSERT OR IGNORE INTO schema_migrations(version) VALUES (6)")
        db.execute("INSERT OR IGNORE INTO schema_migrations(version) VALUES (7)")
        # 8: every plausible ball candidate per sample, for the offline ball tracker.
        if "ball_candidates_json" not in {row[1] for row in db.execute("PRAGMA table_info(analysis_frames)")}:
            db.execute("ALTER TABLE analysis_frames ADD COLUMN ball_candidates_json TEXT")
        db.execute("INSERT OR IGNORE INTO schema_migrations(version) VALUES (8)")


def one(sql: str, args: tuple = ()) -> dict | None:
    with connect() as db:
        row = db.execute(sql, args).fetchone()
        return dict(row) if row else None


def all_rows(sql: str, args: tuple = ()) -> list[dict]:
    with connect() as db:
        return [dict(row) for row in db.execute(sql, args).fetchall()]


def execute(sql: str, args: tuple = ()) -> None:
    with connect() as db:
        db.execute(sql, args)


def new_id() -> str:
    return uuid4().hex


def enqueue(match_id: str, params: dict) -> str:
    job_id = new_id()
    execute("INSERT INTO jobs(id,match_id,status,stage,params) VALUES (?,?,?,?,?)",
            (job_id, match_id, "queued", "waiting", json.dumps(params)))
    return job_id


def claim_job() -> dict | None:
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
        if row is None:
            return None
        db.execute("UPDATE jobs SET status='running', stage='starting', started_at=CURRENT_TIMESTAMP, "
                   "attempt=attempt+1 WHERE id=?", (row["id"],))
        return dict(row)
