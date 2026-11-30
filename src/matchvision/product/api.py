"""Local API for real uploads, persistent analysis, review, and exports."""
from __future__ import annotations

import csv
from contextlib import asynccontextmanager
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import joblib
from pydantic import BaseModel, Field
import pandas as pd

from .db import DATA_DIR, ROOT, all_rows, connect, enqueue, execute, init_db, new_id, one
from .ball_recovery import MOTION_SOURCES
from .calibration import fit_pitch, project
from .settings import ANALYSIS_PROFILES, CONFIG_PATH, MODELS, load_settings, model_status, validate_analysis
from .possession import possession_intervals
from .shot_detection import shot_candidates
from .studio import list_items, scoped_pass_summary
from .studio_video import router as studio_router
from .video import ALLOWED_EXTENSIONS, MAX_UPLOAD_BYTES, VideoError, check_storage, probe_video, render_reviewed_video


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    load_settings()
    yield


app = FastAPI(title="MatchVision AI", version="0.2.0", lifespan=lifespan)
app.include_router(studio_router)


def require_match(match_id: str) -> dict:
    match = one("SELECT * FROM matches WHERE id=?", (match_id,))
    if match is None:
        raise HTTPException(404, "Match not found")
    return match


def latest_job(match_id: str, *, completed: bool = False) -> dict | None:
    status_filter = " AND status='completed'" if completed else ""
    order = "finished_at" if completed else "created_at"
    row = one(f"SELECT * FROM jobs WHERE match_id=?{status_filter} ORDER BY {order} DESC, rowid DESC LIMIT 1",
              (match_id,))
    if row:
        row["warnings"] = json.loads(row["warnings"])
        row["params"] = json.loads(row["params"])
    return row


def parse_color(value: str) -> str:
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise HTTPException(422, "Team colors need six-digit hex values")
    return value.lower()


def params_for_match(match: dict, overrides: dict | None = None) -> dict:
    params = load_settings()["analysis"].copy()
    profile = (overrides or {}).get("profile", "standard")
    params.update(ANALYSIS_PROFILES[profile])
    params.update(overrides or {})
    params["profile"] = profile
    params["device"] = params.get("device", "cpu")
    params["pipeline_version"] = "5"
    if params["model"] not in MODELS or not MODELS[params["model"]]["path"].is_file():
        raise HTTPException(422, "Selected model checkpoint is not installed")
    start = float(params.get("start_seconds", 0))
    end = float(params.get("end_seconds", min(match["duration"], start + params["max_seconds"])))
    if not 0 <= start < end <= match["duration"] + 0.01:
        raise HTTPException(422, "Selected time range is outside the video")
    if end - start > params["max_seconds"]:
        raise HTTPException(422, f"Selected range exceeds {params['max_seconds']} seconds")
    try:
        validate_analysis(params)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    params["start_seconds"], params["end_seconds"] = start, end
    return params


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "database": DATA_DIR.joinpath("matchvision.sqlite3").is_file(),
            "models": model_status(), "worker_concurrency": 1}


@app.get("/api/settings")
def settings() -> dict:
    return {"config": load_settings(), "models": model_status()}


class SettingsPatch(BaseModel):
    model: str | None = None
    image_size: int | None = None
    max_width: int | None = None
    frame_stride: int | None = None
    player_confidence: float | None = None
    ball_confidence: float | None = None
    ball_association_confidence: float | None = None
    max_seconds: int | None = None
    possession_distance_fraction: float | None = None
    confirmation_frames: int | None = None
    missing_ball_grace_frames: int | None = None
    team_color_distance: float | None = None


@app.patch("/api/settings")
def update_settings(patch: SettingsPatch) -> dict:
    import yaml
    data = load_settings()
    data["analysis"].update(patch.model_dump(exclude_none=True))
    try:
        validate_analysis(data["analysis"])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not MODELS[data["analysis"]["model"]]["path"].is_file():
        raise HTTPException(422, "Selected checkpoint is not installed")
    temporary = CONFIG_PATH.with_suffix(".yaml.tmp")
    temporary.write_text(yaml.safe_dump(data, sort_keys=False))
    temporary.replace(CONFIG_PATH)
    return settings()


@app.get("/api/dashboard")
def dashboard() -> dict:
    return {"matches": one("SELECT COUNT(*) AS n FROM matches")["n"],
            "completed": one("SELECT COUNT(DISTINCT match_id) AS n FROM jobs WHERE status='completed'")["n"],
            "active_jobs": one("SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running')")["n"],
            "video_hours": round((one("SELECT COALESCE(SUM(duration),0) AS total FROM matches")["total"] / 3600), 2),
            "recent": list_matches(limit=6), "health": health()}


def list_matches(search: str = "", limit: int = 100) -> list[dict]:
    rows = all_rows("SELECT * FROM matches WHERE title LIKE ? OR team_a LIKE ? OR team_b LIKE ? "
                    "ORDER BY created_at DESC LIMIT ?", (f"%{search}%",) * 3 + (min(limit, 200),))
    for row in rows:
        row["job"] = latest_job(row["id"])
    return rows


@app.get("/api/matches")
def matches(search: str = "") -> list[dict]:
    return list_matches(search)


@app.post("/api/matches", status_code=201)
async def upload_match(file: UploadFile = File(...), title: str = Form(...),
                       team_a: str = Form("Team A"), team_b: str = Form("Team B"),
                       color_a: str = Form("#d74a52"), color_b: str = Form("#e6e9ed"),
                       match_date: str | None = Form(None),
                       match_type: str = Form("unknown")) -> dict:
    if not title.strip() or len(title) > 120 or len(team_a) > 80 or len(team_b) > 80:
        raise HTTPException(422, "Match and team names must be concise")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(422, "Supported formats: MP4, MOV, MKV, WEBM")
    color_a, color_b = parse_color(color_a), parse_color(color_b)
    if match_type not in ("eleven_a_side", "small_sided", "training", "unknown"):
        raise HTTPException(422, "Invalid match type")
    match_id = new_id()
    upload_dir = DATA_DIR / "matches" / match_id
    upload_dir.mkdir(parents=True, exist_ok=False)
    path = upload_dir / f"upload{suffix}"
    size = 0
    try:
        check_storage(DATA_DIR, 0)
        with path.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise VideoError("Video exceeds the 2 GiB local upload limit")
                output.write(chunk)
        check_storage(DATA_DIR, size)
        info = probe_video(path)
        with connect() as db:
            db.execute("INSERT INTO matches(id,title,team_a,team_b,color_a,color_b,match_date,match_type,"
                       "original_path,file_name,file_bytes,duration,width,height,fps) "
                       "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (match_id, title.strip(), team_a.strip() or "Team A", team_b.strip() or "Team B",
                        color_a, color_b, match_date, match_type, str(path), Path(file.filename or "video").name,
                        size, info["duration"], info["width"], info["height"], info["fps"]))
    except (VideoError, OSError) as exc:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(422, str(exc)) from exc
    finally:
        await file.close()
    return {"match": require_match(match_id), "video": info}


class MatchPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    team_a: str | None = Field(default=None, min_length=1, max_length=80)
    team_b: str | None = Field(default=None, min_length=1, max_length=80)
    color_a: str | None = None
    color_b: str | None = None
    match_date: str | None = None
    match_type: Literal["eleven_a_side", "small_sided", "training", "unknown"] | None = None


@app.patch("/api/matches/{match_id}")
def update_match(match_id: str, patch: MatchPatch) -> dict:
    require_match(match_id)
    data = patch.model_dump(exclude_unset=True)
    if not data:
        return require_match(match_id)
    for key in ("color_a", "color_b"):
        if key in data:
            data[key] = parse_color(data[key])
    with connect() as db:
        for field, value in data.items():
            db.execute(f"UPDATE matches SET {field}=?, updated_at=CURRENT_TIMESTAMP WHERE id=?", (value, match_id))
    return require_match(match_id)


@app.delete("/api/matches/{match_id}", status_code=204)
def delete_match(match_id: str) -> Response:
    require_match(match_id)
    active = one("SELECT id FROM jobs WHERE match_id=? AND status IN ('queued','running')", (match_id,))
    if active:
        raise HTTPException(409, "Cancel active analysis before deleting this match")
    with connect() as db:
        db.execute("DELETE FROM matches WHERE id=?", (match_id,))
    shutil.rmtree(DATA_DIR / "matches" / match_id, ignore_errors=True)
    return Response(status_code=204)


@app.get("/api/matches/{match_id}")
def match_detail(match_id: str) -> dict:
    match = require_match(match_id)
    match["job"] = latest_job(match_id)
    match["events"] = all_rows("SELECT * FROM events WHERE match_id=? ORDER BY time_seconds", (match_id,))
    return match


@app.get("/api/matches/{match_id}/thumbnail")
def match_thumbnail(match_id: str) -> FileResponse:
    match = require_match(match_id)
    source = Path(match["original_path"]).resolve()
    if not source.is_relative_to(DATA_DIR) or not source.is_file():
        raise HTTPException(404, "Source video is missing")
    destination = DATA_DIR / "matches" / match_id / "thumbnail.jpg"
    if not destination.is_file():
        temporary = destination.with_suffix(".jpg.tmp")
        try:
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y",
                            "-ss", str(min(5.0, match["duration"] * .25)), "-i", str(source),
                            "-frames:v", "1", "-vf", "scale=960:-2", "-q:v", "3", "-f", "image2",
                            str(temporary)], check=True, capture_output=True, timeout=25)
            temporary.replace(destination)
        except (OSError, subprocess.SubprocessError) as exc:
            temporary.unlink(missing_ok=True)
            raise HTTPException(500, "Could not extract match thumbnail") from exc
    return FileResponse(destination, media_type="image/jpeg")


class AnalyzeRequest(BaseModel):
    camera_view: Literal["standard", "overhead_sunlit"] | None = None
    overhead_right_exclusion: float | None = Field(default=None, ge=0, le=.5)
    model: str | None = None
    profile: Literal["quick", "standard", "high_detail", "review_first", "evidence_review"] | None = None
    device: Literal["cpu", "mps"] | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    image_size: int | None = None
    max_width: int | None = None
    frame_stride: int | None = None
    player_confidence: float | None = None
    ball_confidence: float | None = None
    ball_association_confidence: float | None = None
    possession_distance_fraction: float | None = None
    confirmation_frames: int | None = None
    missing_ball_grace_frames: int | None = None
    team_color_distance: float | None = None


@app.post("/api/matches/{match_id}/analyze", status_code=202)
def start_analysis(match_id: str, request: AnalyzeRequest) -> dict:
    match = require_match(match_id)
    active = one("SELECT id FROM jobs WHERE match_id=? AND status IN ('queued','running')", (match_id,))
    if active:
        raise HTTPException(409, "An analysis is already queued or running")
    overrides = request.model_dump(exclude_none=True)
    params = params_for_match(match, overrides)
    job_id = enqueue(match_id, params)
    return {"job_id": job_id, "status": "queued", "params": params}


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str) -> dict:
    row = one("SELECT * FROM jobs WHERE id=?", (job_id,))
    if not row:
        raise HTTPException(404, "Job not found")
    row["warnings"] = json.loads(row["warnings"])
    row["params"] = json.loads(row["params"])
    return row


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = job_detail(job_id)
    if job["status"] == "queued":
        execute("UPDATE jobs SET status='cancelled', stage='cancelled', finished_at=CURRENT_TIMESTAMP WHERE id=?", (job_id,))
    elif job["status"] == "running":
        execute("UPDATE jobs SET cancel_requested=1, stage='cancelling' WHERE id=?", (job_id,))
    return job_detail(job_id)


@app.post("/api/jobs/{job_id}/retry", status_code=202)
def retry_job(job_id: str) -> dict:
    job = job_detail(job_id)
    if job["status"] not in ("failed", "cancelled"):
        raise HTTPException(409, "Only failed or cancelled jobs can be retried")
    active = one("SELECT id FROM jobs WHERE match_id=? AND status IN ('queued','running')", (job["match_id"],))
    if active:
        raise HTTPException(409, "Another analysis is active")
    new_job = enqueue(job["match_id"], job["params"])
    return {"job_id": new_job, "status": "queued"}


def _possession_reviews(match_id: str) -> list[dict]:
    return all_rows("SELECT id,new_value FROM corrections WHERE match_id=? AND target_type='possession_segment' "
                    "ORDER BY created_at,rowid", (match_id,))


def _corrected_frames(job: dict | None, reviews: list[dict]) -> list[dict]:
    if not job:
        return []
    rows = all_rows("SELECT frame_number,time_seconds,ball_status,ball_x,ball_y,ball_confidence,"
                    "ball_source,ball_candidate_count,ball_rejection_reason,"
                    "possession,possession_reason,players_json FROM analysis_frames WHERE job_id=? "
                    "ORDER BY frame_number", (job["id"],))
    overrides = [json.loads(item["new_value"]) for item in reviews]
    for row in rows:
        row["players"] = json.loads(row.pop("players_json"))
        row["original_possession"] = row["possession"]
        row["original_possession_reason"] = row["possession_reason"]
        for override in overrides:
            if override["start"] <= row["time_seconds"] <= override["end"]:
                row["possession"] = override["team"]
                row["possession_reason"] = "manual_review"
    return rows


def evidence_assessment(frames: list[dict], counts: dict[str, int]) -> dict:
    """Report evidence coverage, not a model accuracy estimate."""
    if not frames:
        return {"level": "pending", "reasons": ["No completed frame analysis yet"]}
    total = len(frames)
    ball = sum(row["ball_status"] == "observed" for row in frames)
    people = sum(bool(row["players"]) for row in frames)
    assigned = sum(any(player.get("team") in ("A", "B") for player in row["players"])
                   for row in frames)
    reasons = []
    if people / total < .2:
        reasons.append("Players were detected in fewer than 20% of sampled frames")
    if ball / total < .2:
        reasons.append("A ball candidate was observed in fewer than 20% of sampled frames")
    if assigned / total < .2:
        reasons.append("Team-assigned players appear in fewer than 20% of sampled frames")
    if counts["unknown"] / total > .8:
        reasons.append("More than 80% of sampled possession remains unknown")
    level = ("unsupported" if people / total < .01 and total >= 30 else
             "insufficient" if reasons else "review_required")
    if level == "unsupported":
        reasons.insert(0, "This footage has no usable player detections; possession and tactical analysis are unsupported")
    if not reasons:
        reasons.append("Coverage is sufficient for manual review; detection accuracy is not validated")
    return {"level": level, "reasons": reasons,
            "coverage": {"ball_candidate_frames": round(ball / total, 3),
                         "people_frames": round(people / total, 3),
                         "team_assigned_frames": round(assigned / total, 3),
                         "unknown_possession_frames": round(counts["unknown"] / total, 3)}}


def _candidate_id(run_id: str, candidate: dict) -> str:
    identity = f"{run_id}:{candidate['track_id']}:{candidate['team']}:{candidate['start']:.6f}:{candidate['end']:.6f}"
    return hashlib.sha256(identity.encode()).hexdigest()[:24]


def _candidate_decisions(match_id: str) -> dict[str, str]:
    rows = all_rows(
        "SELECT target_id,new_value FROM corrections WHERE match_id=? AND target_type='shot_candidate' ORDER BY rowid",
        (match_id,),
    )
    return {row["target_id"]: row["new_value"] for row in rows}


@app.get("/api/matches/{match_id}/analysis")
def match_analysis(match_id: str) -> dict:
    match = require_match(match_id)
    run = latest_job(match_id, completed=True)
    review_rows = _possession_reviews(match_id)
    frames = _corrected_frames(run, review_rows)
    counts = {key: sum(row["possession"] == key for row in frames)
              for key in ("A", "B", "contested", "unknown")}
    events = all_rows("SELECT * FROM events WHERE match_id=? ORDER BY time_seconds", (match_id,))
    params = run["params"] if run else {}
    intervals = possession_intervals(frames, params.get("end_seconds", match["duration"]),
                                     params.get("frame_stride", 1) / match["fps"])
    seconds = {key: round(sum(interval["duration"] for interval in intervals
                             if interval["state"] == key), 6) for key in counts}
    overhead = params.get("camera_view") == "overhead_sunlit"
    analysis_width = min(match["width"], params.get("max_width", match["width"]))
    candidates = [] if overhead else shot_candidates(frames, analysis_width)
    decisions = _candidate_decisions(match_id) if candidates else {}
    for candidate in candidates:
        candidate["id"] = _candidate_id(run["id"], candidate)
        if decisions.get(candidate["id"]) == "dismissed":
            candidate["status"] = "dismissed"
            continue
        for event in events:
            if (event["kind"] == "shot" and event["team"] == candidate["team"] and
                    candidate["start"] - .1 <= event["time_seconds"] <= candidate["end"] + .1):
                candidate["status"] = "matched_reviewed_shot"
                candidate["reviewed_event_id"] = event["id"]
                break
    review_revision = hashlib.sha256(json.dumps(review_rows, sort_keys=True).encode()).hexdigest()[:12]
    xg = {key: (round(sum(e["xg"] or 0 for e in events if e["kind"] == "shot" and e["team"] == key), 3)
                if any(e["xg"] is not None for e in events if e["kind"] == "shot" and e["team"] == key) else None)
          for key in ("A", "B")}
    items = list_items(match_id)
    return {"match": match, "job": latest_job(match_id), "analysis_run": run,
            "studio_items": items, "pass_analysis": scoped_pass_summary(items, events),
            "review_revision": review_revision, "frames": frames, "possession_intervals": intervals,
            "summary": {"frames": len(frames), "possession_counts": counts,
                        "possession_seconds": seconds, "analyzed_seconds": round(sum(seconds.values()), 6),
                        "possession_share_all_frames": {key: value / len(frames) if frames else None
                                                        for key, value in counts.items()},
                        "ball_observed_frames": sum(row["ball_status"] == "observed" for row in frames),
                        "ball_motion_frames": sum(row["ball_status"] == "observed" and row["ball_source"] in MOTION_SOURCES
                                                  for row in frames),
                        "xg_verified_manual_shots": xg,
                        "shots_verified": sum(e["kind"] == "shot" for e in events)},
            "events": events,
            "shot_candidates": candidates,
            "shot_detection_status": ("unsupported_camera" if overhead else
                                      "review_required" if frames else "no_analysis"),
            "evidence_assessment": evidence_assessment(frames, counts),
            "limitations": ["Possession is an unvalidated estimate unless manually reviewed",
                            "xG comes only from manually verified shot locations, not automatic video events"]}


class CandidateDecision(BaseModel):
    status: Literal["dismissed", "pending"]


@app.put("/api/matches/{match_id}/shot-candidates/{candidate_id}")
def review_candidate(match_id: str, candidate_id: str, decision: CandidateDecision) -> dict:
    report = match_analysis(match_id)
    candidate = next((entry for entry in report["shot_candidates"] if entry["id"] == candidate_id), None)
    if candidate is None:
        raise HTTPException(404, "Shot cue not found in the current analysis run")
    if candidate.get("reviewed_event_id"):
        raise HTTPException(409, "This cue already has a reviewed shot. Edit the linked shot first.")
    with connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        last = connection.execute(
            "SELECT new_value FROM corrections WHERE match_id=? AND target_type='shot_candidate' "
            "AND target_id=? ORDER BY rowid DESC LIMIT 1", (match_id, candidate_id),
        ).fetchone()
        previous = last["new_value"] if last else "pending"
        if previous != decision.status:
            connection.execute(
                "INSERT INTO corrections(id,match_id,target_type,target_id,field,previous_value,new_value,reason) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (new_id(), match_id, "shot_candidate", candidate_id, "status", previous, decision.status,
                 "Analyst cue review"),
            )
    return {"id": candidate_id, "status": decision.status}


class ShotCreate(BaseModel):
    time_seconds: float = Field(ge=0)
    team: Literal["A", "B"]
    x: float = Field(ge=0, le=120)
    y: float = Field(ge=0, le=80)
    body_part: Literal["Right Foot", "Left Foot", "Head", "Other"] = "Right Foot"
    technique: Literal["Normal", "Volley", "Half Volley", "Lob", "Backheel", "Diving Header", "Overhead Kick"] = "Normal"


class PitchLandmark(BaseModel):
    image_x: float = Field(ge=0, le=1)
    image_y: float = Field(ge=0, le=1)
    pitch_x: float = Field(ge=0, le=120)
    pitch_y: float = Field(ge=0, le=90)


class PitchCalibration(BaseModel):
    length: float = Field(gt=0, le=120)
    width: float = Field(gt=0, le=90)
    landmarks: list[PitchLandmark] = Field(min_length=5, max_length=5)
    dimension_basis: Literal["measured", "nominal"] = "measured"


def _calibration_frame(match_id: str, job_id: str, frame_number: int) -> tuple[dict, dict, dict]:
    match = require_match(match_id)
    run = one("SELECT params FROM jobs WHERE id=? AND match_id=? AND status='completed'", (job_id, match_id))
    frame = one("SELECT * FROM analysis_frames WHERE job_id=? AND frame_number=?", (job_id, frame_number)) if run else None
    if frame is None or run is None:
        raise HTTPException(404, "Sampled frame not found in this completed analysis")
    return match, json.loads(run["params"]), frame


@app.get("/api/matches/{match_id}/runs/{job_id}/frames/{frame_number}.jpg")
def sampled_frame_image(match_id: str, job_id: str, frame_number: int) -> Response:
    import cv2
    match, _, _ = _calibration_frame(match_id, job_id, frame_number)
    source = Path(match["original_path"]).resolve()
    if not source.is_relative_to(DATA_DIR) or not source.is_file():
        raise HTTPException(404, "Source video is missing")
    capture = cv2.VideoCapture(str(source))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok:
        raise HTTPException(422, "The sampled frame could not be decoded")
    height, width = image.shape[:2]
    if width > 1280:
        image = cv2.resize(image, (1280, round(height * 1280 / width)), interpolation=cv2.INTER_AREA)
    encoded, jpg = cv2.imencode(".jpg", image)
    if not encoded:
        raise HTTPException(500, "Frame preview could not be encoded")
    return Response(jpg.tobytes(), media_type="image/jpeg")


def _calibration_result(calibration: PitchCalibration, match: dict, params: dict, frame: dict) -> dict:
    import cv2
    import numpy as np
    image = [[item.image_x, item.image_y] for item in calibration.landmarks]
    pitch = [[item.pitch_x, item.pitch_y] for item in calibration.landmarks]
    if any(x > calibration.length or y > calibration.width for x, y in pitch):
        raise HTTPException(422, "Each landmark must lie within the measured pitch")
    try:
        matrix, error = fit_pitch(image, pitch)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    hull = cv2.convexHull(np.asarray(image[:4], dtype=np.float32))
    scale = min(1, params.get("max_width", match["width"]) / match["width"])
    width, height = round(match["width"] * scale), round(match["height"] * scale)

    def position(x: float, y: float) -> tuple[float, float] | None:
        normalized = (x / width, y / height)
        if cv2.pointPolygonTest(hull, normalized, False) < 0:
            return None
        result = project(matrix, normalized)
        if result is None or not (0 <= result[0] <= calibration.length and 0 <= result[1] <= calibration.width):
            return None
        return result

    players = []
    for player in json.loads(frame["players_json"]):
        x1, y1, x2, y2 = player["box"]
        ground_y = (y1 + y2) / 2 if player.get("source") == "overhead_shadow" else y2
        point = position((x1 + x2) / 2, ground_y)
        if point is not None:
            players.append({"track_id": player["track_id"], "team": player["team"], "point": point})
    # A single homography cannot locate an airborne ball on the ground.
    return {"calibration": calibration.model_dump(), "check_error_m": round(error, 3),
            "frame_number": frame["frame_number"], "time_seconds": frame["time_seconds"],
            "players": players, "coordinate_space": "pitch_meters", "source": "manual_frame_landmarks"}


@app.get("/api/matches/{match_id}/runs/{job_id}/frames/{frame_number}/calibration")
def get_calibration(match_id: str, job_id: str, frame_number: int) -> dict | None:
    match, params, frame = _calibration_frame(match_id, job_id, frame_number)
    row = one("SELECT landmarks FROM pitch_calibrations WHERE job_id=? AND frame_number=?", (job_id, frame_number))
    return _calibration_result(PitchCalibration.model_validate_json(row["landmarks"]), match, params, frame) if row else None


@app.put("/api/matches/{match_id}/runs/{job_id}/frames/{frame_number}/calibration")
def save_calibration(match_id: str, job_id: str, frame_number: int, calibration: PitchCalibration) -> dict:
    match, params, frame = _calibration_frame(match_id, job_id, frame_number)
    result = _calibration_result(calibration, match, params, frame)
    serialized = calibration.model_dump_json()
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute("SELECT landmarks FROM pitch_calibrations WHERE job_id=? AND frame_number=?",
                              (job_id, frame_number)).fetchone()
        if previous is None or previous["landmarks"] != serialized:
            db.execute("INSERT INTO corrections(id,match_id,target_type,target_id,field,previous_value,new_value,reason) "
                       "VALUES (?,?,?,?,?,?,?,?)",
                       (new_id(), match_id, "pitch_calibration", f"{job_id}:{frame_number}", "landmarks",
                        previous["landmarks"] if previous else None, serialized, "Manual frame calibration"))
            db.execute("INSERT INTO pitch_calibrations(job_id,frame_number,landmarks) VALUES (?,?,?) "
                       "ON CONFLICT(job_id,frame_number) DO UPDATE SET landmarks=excluded.landmarks",
                       (job_id, frame_number, serialized))
    return result


def estimate_xg(shot: ShotCreate) -> float:
    import math
    import numpy as np
    model_path = ROOT / "models/xg/xg_event_model.joblib"
    if not model_path.is_file():
        raise HTTPException(503, "Event xG model is not installed")
    a = np.array([120-shot.x, 36-shot.y])
    b = np.array([120-shot.x, 44-shot.y])
    angle = math.atan2(abs(float(np.linalg.det(np.stack([a, b])))), float(np.dot(a, b)))
    features = pd.DataFrame([{"distance": math.hypot(120-shot.x, 40-shot.y), "angle": angle,
                              "body_part": shot.body_part, "technique": shot.technique}])
    model = joblib.load(model_path)
    return float(model.predict_proba(features)[0, 1])


@app.post("/api/matches/{match_id}/shots", status_code=201)
def create_shot(match_id: str, shot: ShotCreate) -> dict:
    match = require_match(match_id)
    if shot.time_seconds > match["duration"]:
        raise HTTPException(422, "Shot time exceeds video duration")
    xg = estimate_xg(shot) if match["match_type"] == "eleven_a_side" else None
    event_id = new_id()
    execute("INSERT INTO events(id,match_id,time_seconds,kind,team,x,y,body_part,technique,xg,source,status) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (event_id, match_id, shot.time_seconds, "shot", shot.team, shot.x, shot.y,
             shot.body_part, shot.technique, xg, "manual_video_review",
             "verified" if xg is not None else "verified_shot_xg_unavailable"))
    return one("SELECT * FROM events WHERE id=?", (event_id,))


@app.patch("/api/events/{event_id}")
def update_shot(event_id: str, shot: ShotCreate, reason: str = "review correction") -> dict:
    before = one("SELECT * FROM events WHERE id=? AND kind='shot'", (event_id,))
    if not before:
        raise HTTPException(404, "Shot event not found")
    match = require_match(before["match_id"])
    if shot.time_seconds > match["duration"]:
        raise HTTPException(422, "Shot time exceeds video duration")
    xg = estimate_xg(shot) if match["match_type"] == "eleven_a_side" else None
    new_values = {**shot.model_dump(), "xg": xg,
                  "status": "verified" if xg is not None else "verified_shot_xg_unavailable"}
    with connect() as db:
        for field, value in new_values.items():
            if before[field] != value:
                db.execute("INSERT INTO corrections(id,match_id,target_type,target_id,field,previous_value,new_value,reason) "
                           "VALUES (?,?,?,?,?,?,?,?)",
                           (new_id(), before["match_id"], "event", event_id, field,
                            json.dumps(before[field]), json.dumps(value), reason))
                db.execute(f"UPDATE events SET {field}=? WHERE id=?", (value, event_id))
    return one("SELECT * FROM events WHERE id=?", (event_id,))


class PossessionCorrection(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    team: Literal["A", "B", "contested", "unknown"]
    reason: str = Field(default="manual review", max_length=300)


@app.post("/api/matches/{match_id}/possession-corrections", status_code=201)
def correct_possession(match_id: str, correction: PossessionCorrection) -> dict:
    match = require_match(match_id)
    if correction.end <= correction.start or correction.end > match["duration"]:
        raise HTTPException(422, "Invalid correction time range")
    correction_id = new_id()
    execute("INSERT INTO corrections(id,match_id,target_type,target_id,field,new_value,reason) "
            "VALUES (?,?,?,?,?,?,?)",
            (correction_id, match_id, "possession_segment", correction_id, "team",
             json.dumps({"start": correction.start, "end": correction.end, "team": correction.team}),
             correction.reason))
    return {"id": correction_id, **correction.model_dump()}


@app.get("/api/matches/{match_id}/corrections")
def corrections(match_id: str) -> list[dict]:
    require_match(match_id)
    return all_rows("SELECT * FROM corrections WHERE match_id=? ORDER BY created_at, rowid", (match_id,))


def _safe_artifact(match_id: str, kind: str, job_id: str | None = None) -> Path:
    require_match(match_id)
    row = one("SELECT path FROM artifacts WHERE match_id=? AND kind=? AND (? IS NULL OR job_id=?) "
              "ORDER BY created_at DESC, rowid DESC LIMIT 1", (match_id, kind, job_id, job_id))
    if not row:
        raise HTTPException(404, f"{kind} video is not ready")
    path = Path(row["path"]).resolve()
    if not path.is_relative_to(DATA_DIR) or not path.is_file():
        raise HTTPException(404, "Video artifact is missing")
    return path


def _reviewed_artifact(match_id: str, revision: str | None = None) -> Path:
    requested = None
    if revision is not None:
        identity = re.fullmatch(r"([0-9a-f]{32})-([0-9a-f]{12})", revision)
        if identity is None:
            raise HTTPException(422, "Invalid annotated video revision")
        run_id, requested = identity.groups()
        run = one("SELECT * FROM jobs WHERE id=? AND match_id=? AND status='completed'", (run_id, match_id))
        if run:
            run["params"] = json.loads(run["params"])
    else:
        run = latest_job(match_id, completed=True)
    if not run:
        raise HTTPException(404, "Annotated video is not ready")
    raw = _safe_artifact(match_id, "annotated", run["id"])
    corrections = _possession_reviews(match_id)
    key = hashlib.sha256(json.dumps(corrections, sort_keys=True).encode()).hexdigest()[:12]
    if requested and requested != key:
        if requested == hashlib.sha256(b"[]").hexdigest()[:12]:
            return raw
        cached = raw.parent / f"reviewed_{requested}.mp4"
        if cached.is_file():
            return cached
        raise HTTPException(404, "This annotated video revision is no longer cached")
    if not corrections:
        return raw
    destination = raw.parent / f"reviewed_{key}.mp4"
    if not destination.is_file():
        temporary = raw.parent / f".reviewed_{key}_{new_id()}.mp4"
        try:
            render_reviewed_video(raw, temporary, _corrected_frames(run, corrections))
            temporary.replace(destination)
        except VideoError as exc:
            raise HTTPException(507, str(exc)) from exc
        finally:
            temporary.unlink(missing_ok=True)
    return destination


@app.get("/api/matches/{match_id}/video/{kind}")
def video_asset(match_id: str, kind: Literal["original", "annotated", "raw_annotated"],
                revision: str | None = None) -> FileResponse:
    path = (_reviewed_artifact(match_id, revision) if kind == "annotated" else
            _safe_artifact(match_id, "annotated" if kind == "raw_annotated" else "original"))
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/matches/{match_id}/export/{kind}")
def export_match(match_id: str, kind: Literal["json", "timeline.csv", "events.csv", "player_tracks.csv",
                                             "possession_sequences.csv", "match_stats.csv", "annotated.mp4", "raw_annotated.mp4"]):
    if kind == "annotated.mp4":
        return FileResponse(_reviewed_artifact(match_id), media_type="video/mp4",
                            filename=f"matchvision-{match_id[:8]}.mp4")
    if kind == "raw_annotated.mp4":
        return FileResponse(_safe_artifact(match_id, "annotated"), media_type="video/mp4",
                            filename=f"matchvision-{match_id[:8]}-raw.mp4")
    analysis = match_analysis(match_id)
    if kind == "json":
        return JSONResponse(analysis, headers={"Content-Disposition": f'attachment; filename="matchvision-{match_id[:8]}.json"'})
    if kind == "timeline.csv":
        rows = iter(analysis["frames"])
        columns = ["frame_number", "time_seconds", "ball_status", "ball_x", "ball_y", "ball_confidence",
                   "ball_source", "ball_candidate_count", "ball_rejection_reason", "original_possession",
                   "possession", "possession_reason"]
    elif kind == "player_tracks.csv":
        rows = ({
            "frame_number": frame["frame_number"], "time_seconds": frame["time_seconds"], **player,
            **dict(zip(("x1_px", "y1_px", "x2_px", "y2_px"), player["box"])),
        } for frame in analysis["frames"] for player in frame["players"])
        columns = ["frame_number", "time_seconds", "track_id", "team", "class", "confidence", "source",
                   "x1_px", "y1_px", "x2_px", "y2_px"]
    elif kind == "possession_sequences.csv":
        rows = iter(analysis["possession_intervals"])
        columns = ["start", "end", "duration", "state", "reviewed", "frames"]
    elif kind == "match_stats.csv":
        summary = analysis["summary"]
        rows = (
            {"state": state, "sampled_frames": count, "seconds": summary["possession_seconds"][state],
             "share_of_all_frames": summary["possession_share_all_frames"][state],
             "verified_shots": (sum(event["team"] == state and event["kind"] == "shot"
                                    for event in analysis["events"]) if state in ("A", "B") else None),
             "verified_xg": summary["xg_verified_manual_shots"].get(state),
             **{key: analysis["pass_analysis"].get(state, {}).get(key)
                for key in ("attempted", "complete", "completion", "xa")}}
            for state, count in summary["possession_counts"].items()
        )
        columns = ["state", "sampled_frames", "seconds", "share_of_all_frames", "verified_shots",
                   "verified_xg", "attempted", "complete", "completion", "xa"]
    else:
        tags = [{"time_seconds": item["time"], "source": "manual_tag", "status": "reviewed", **item,
                 "kind": "tag", "event_analysis_job_id": item["run_id"]}
                for item in analysis["studio_items"] if item["kind"] == "tag"]
        rows = iter(sorted([*analysis["events"], *tags], key=lambda row: row["time_seconds"]))
        columns = ["id", "time_seconds", "kind", "team", "x", "y", "xg", "source", "status", "category",
                   "note", "outcome", "sender", "receiver", "event_analysis_job_id", "assisted_shot"]
    run = analysis["analysis_run"]
    metadata = {"analysis_job_id": run["id"] if run else None, "review_revision": analysis["review_revision"]}
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=columns + list(metadata), extrasaction="ignore")
    writer.writeheader()
    # Guard spreadsheet cells whose content is entered by an analyst.
    def csv_row(row: dict) -> dict:
        row = {**row, **metadata}
        for field in ("category", "note"):
            value = row.get(field)
            if isinstance(value, str) and value.lstrip(" ").startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
                row[field] = "'" + value
        return row
    writer.writerows(csv_row(row) for row in rows)
    return Response(output.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="matchvision-{match_id[:8]}-{kind}"'})


@app.get("/api/matches/{match_id}/highlights/{event_id}.mp4")
def export_shot_highlight(match_id: str, event_id: str, padding: float = 2) -> FileResponse:
    match = require_match(match_id)
    if not 0.25 <= padding <= 10:
        raise HTTPException(422, "Choose between 0.25 and 10 seconds of padding")
    event = one("SELECT id,time_seconds FROM events WHERE match_id=? AND id=? AND kind='shot' "
                "AND status IN ('verified','verified_shot_xg_unavailable')", (match_id, event_id))
    if not event:
        raise HTTPException(404, "Reviewed shot not found")
    source = Path(match["original_path"]).resolve()
    if not source.is_relative_to(DATA_DIR) or not source.is_file():
        raise HTTPException(404, "Source video is missing")
    start = max(0, event["time_seconds"] - padding)
    end = min(match["duration"], event["time_seconds"] + padding)
    identity = f"{event_id}:{start:.6f}:{end:.6f}"
    key = hashlib.sha256(identity.encode()).hexdigest()[:16]
    destination = source.parent / f"highlight_{key}.mp4"
    if not destination.is_file():
        temporary = source.parent / f".highlight_{new_id()}.mp4"
        try:
            check_storage(source.parent, min(source.stat().st_size, 256 * 1024**2))
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.6f}",
                            "-i", str(source), "-t", f"{end-start:.6f}", "-map", "0:v:0",
                            "-map", "0:a?", "-vf", "scale='min(1280,iw)':-2",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                            "-c:a", "aac", "-movflags", "+faststart", str(temporary)],
                           check=True, capture_output=True, timeout=60)
            temporary.replace(destination)
        except VideoError as exc:
            raise HTTPException(507, str(exc)) from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise HTTPException(500, "Could not render the shot highlight") from exc
        finally:
            temporary.unlink(missing_ok=True)
    return FileResponse(destination, media_type="video/mp4", filename=f"shot-{event_id[:8]}.mp4")


FRONTEND = ROOT / "frontend/dist"
if FRONTEND.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
