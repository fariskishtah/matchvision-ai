"""Streaming football inference with explicit observed, predicted, and unknown ball states."""
from __future__ import annotations

from collections import Counter, deque
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Callable

import cv2
import numpy as np
import yaml

from .settings import MODELS, ROOT


class AnalysisCancelled(Exception):
    pass


def _rgb(hex_color: str) -> np.ndarray:
    value = hex_color.lstrip("#")
    if len(value) != 6:
        raise ValueError("Team color must be a six-digit hex value")
    return np.array([int(value[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def _jersey_rgb(frame: np.ndarray, box: tuple[int, int, int, int], allow_pale: bool = False) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]
    x1, x2, y1, y2 = max(0, x1), min(w, x2), max(0, y1), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 16:
        return None
    crop = frame[y1 + (y2-y1)//5:y1 + (y2-y1)//2,
                 x1 + (x2-x1)//4:x2 - (x2-x1)//4]
    if crop.size == 0:
        return None
    pixels = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).reshape(-1, 3)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    if not allow_pale:
        selected = pixels[hsv[:, 1] >= 35]
    else:
        # A pale kit needs a bright-fabric fallback after excluding pitch green.
        green = (hsv[:, 0] >= 35) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 45)
        saturated = pixels[~green & (hsv[:, 1] >= 35)]
        selected = saturated if len(saturated) >= 10 else pixels[~green & (hsv[:, 2] >= 150)]
    return np.median(selected, axis=0) if len(selected) >= 10 else None


def classify_team(color: np.ndarray | None, colors: dict[str, np.ndarray], gap: float) -> str | None:
    if color is None:
        return None
    distances = {team: float(np.linalg.norm(color - prototype)) for team, prototype in colors.items()}
    ordered = sorted(distances, key=distances.get)
    if distances[ordered[0]] > 110 or distances[ordered[1]] - distances[ordered[0]] < gap:
        return None
    return ordered[0]


class BallMemory:
    def __init__(self, max_gap: int = 3):
        self.observed: deque[tuple[int, float, float]] = deque(maxlen=2)
        self.max_gap = max_gap
        self.provisional: tuple[int, float, float] | None = None

    def update(self, frame_index: int, candidate: dict | list[dict] | None,
               width: int = 1280, height: int = 720, source: str = "detector") -> dict:
        candidates = ([candidate] if isinstance(candidate, dict) else candidate) or []
        prediction = None
        gap = None
        if len(self.observed) == 2:
            older, latest = self.observed[0], self.observed[1]
            gap = frame_index - latest[0]
            interval = latest[0] - older[0]
            if interval > 0:
                speed_limit = math.hypot(width, height) * .02
                vx = max(-speed_limit, min(speed_limit, (latest[1] - older[1]) / interval))
                vy = max(-speed_limit, min(speed_limit, (latest[2] - older[2]) / interval))
                # Velocity becomes unreliable after a missed frame or camera movement.
                horizon = min(gap, 1.5)
                prediction = (latest[1] + vx * horizon, latest[2] + vy * horizon)
        elif self.observed:
            latest = self.observed[-1]
            gap = frame_index - latest[0]
            prediction = (latest[1], latest[2])
        gate = math.hypot(width, height) * .05 * (1 + .5 * max(0, (gap or 0) - 3))
        if candidates:
            viable = candidates
            if prediction is not None and gap is not None and gap <= max(6, self.max_gap):
                viable = [item for item in candidates
                          if math.hypot(item["x"] - prediction[0], item["y"] - prediction[1]) <= gate]
            elif prediction is not None and gap is not None:
                previous = self.provisional
                viable = [
                    item for item in candidates
                    if item["confidence"] >= .75
                    or (previous is not None and frame_index == previous[0] + 1
                        and item["confidence"] >= .35
                        and math.hypot(item["x"] - previous[1], item["y"] - previous[2]) <= math.hypot(width, height) * .04)
                ]
            if viable:
                chosen = max(viable, key=lambda item: item["confidence"] -
                             (.3 * math.hypot(item["x"] - prediction[0], item["y"] - prediction[1]) / gate
                              if prediction is not None else 0))
                if chosen["confidence"] >= .12:
                    if gap is not None and gap > max(6, self.max_gap):
                        self.observed.clear()
                    self.provisional = None
                    self.observed.append((frame_index, chosen["x"], chosen["y"]))
                    return {**chosen, "status": "observed", "source": source,
                            "candidate_count": len(candidates), "rejection_reason": None}
                reason = "candidate_below_association_floor"
            else:
                reason = "candidate_outside_motion_gate"
                if gap is not None and gap > max(6, self.max_gap):
                    best = max(candidates, key=lambda item: item["confidence"])
                    self.provisional = ((frame_index, best["x"], best["y"])
                                        if best["confidence"] >= .35 else None)
                    reason = "awaiting_reacquisition_evidence"
            return {"x": None, "y": None, "confidence": max(item["confidence"] for item in candidates),
                    "status": "unreliable_candidate", "source": source,
                    "candidate_count": len(candidates), "rejection_reason": reason}
        self.provisional = None
        if prediction is not None and gap is not None and 0 < gap <= self.max_gap:
            return {"x": prediction[0], "y": prediction[1], "confidence": None,
                    "status": "predicted", "source": "temporal_extrapolation",
                    "candidate_count": 0, "rejection_reason": None}
        return {"x": None, "y": None, "confidence": None, "status": "unknown",
                "source": None, "candidate_count": 0, "rejection_reason": None}


class PossessionState:
    def __init__(self, distance_fraction: float, confirmation_frames: int, grace_frames: int):
        self.distance_fraction = distance_fraction
        self.confirmation_frames = confirmation_frames
        self.grace_frames = grace_frames
        self.current = "unknown"
        self.candidate = None
        self.count = 0
        self.missing = 0

    def update(self, ball: dict, players: list[dict], width: int, height: int,
               min_confidence: float) -> tuple[str, str]:
        if ball["status"] != "observed" or (ball["confidence"] or 0) < min_confidence:
            self.missing += 1
            if self.current in ("A", "B") and self.missing <= self.grace_frames:
                return self.current, "brief_ball_gap"
            self.current, self.candidate, self.count = "unknown", None, 0
            return "unknown", "ball_not_confidently_observed"
        self.missing = 0
        maximum = self.distance_fraction * math.hypot(width, height)
        nearby = sorted(((math.hypot(ball["x"]-p["foot_x"], ball["y"]-p["foot_y"]), p)
                         for p in players if p["team"] in ("A", "B")), key=lambda pair: pair[0])
        nearby = [(distance, player) for distance, player in nearby if distance <= maximum]
        if not nearby:
            self.current, self.candidate, self.count = "unknown", None, 0
            return "unknown", "no_nearby_verified_team"
        observed = nearby[0][1]["team"]
        opponent = next((distance for distance, player in nearby if player["team"] != observed), None)
        if opponent is not None and opponent - nearby[0][0] < maximum * 0.15:
            self.current, self.candidate, self.count = "contested", None, 0
            return "contested", "opposing_players_near_ball"
        if observed == self.current:
            self.candidate, self.count = None, 0
            return self.current, "near_player"
        self.count = self.count + 1 if self.candidate == observed else 1
        self.candidate = observed
        if self.count >= self.confirmation_frames:
            self.current, self.candidate, self.count = observed, None, 0
            return observed, "confirmed_near_player"
        return self.current, "awaiting_confirmation"


def scene_signature(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(histogram, histogram, alpha=1, norm_type=cv2.NORM_L1)
    return small, histogram


def is_hard_cut(previous: tuple[np.ndarray, np.ndarray], current: tuple[np.ndarray, np.ndarray]) -> bool:
    return (float(cv2.absdiff(previous[0], current[0]).mean()) > 47
            and cv2.compareHist(previous[1], current[1], cv2.HISTCMP_BHATTACHARYYA) > .55)


def analyze_match(video: Path, output_dir: Path, params: dict, team_colors: tuple[str, str],
                  progress: Callable[[list[dict], int, int], None], cancelled: Callable[[], bool]) -> dict:
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker

    device = params.get("device", "cpu")
    if device == "mps":
        import torch
        if not torch.backends.mps.is_available():
            raise ValueError("Apple Metal is unavailable in this worker. Queue a CPU analysis instead.")
    model_id = params["model"]
    model_info = MODELS[model_id]
    if not model_info["path"].is_file():
        raise FileNotFoundError(f"Model {model_id} is not installed: {model_info['path']}")
    model = YOLO(str(model_info["path"]))
    names = {int(k): str(v).lower() for k, v in model.names.items()}
    tracker_config = yaml.safe_load((ROOT / "configs/bytetrack_small_ball.yaml").read_text())
    tracker = BYTETracker(SimpleNamespace(**tracker_config))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("Video decoder could not open the upload")
    fps = cap.get(cv2.CAP_PROP_FPS)
    start = float(params.get("start_seconds", 0))
    end = float(params["end_seconds"])
    stride = int(params["frame_stride"])
    start_frame, end_frame = int(start * fps), int(end * fps)
    total = max(1, math.ceil((end_frame - start_frame) / stride))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "annotated_raw.mp4"
    final_path = output_dir / "annotated.mp4"
    writer = None
    ball_memory = BallMemory(params["missing_ball_grace_frames"])
    possession = PossessionState(params["possession_distance_fraction"],
                                 params["confirmation_frames"], params["missing_ball_grace_frames"])
    colors = {"A": _rgb(team_colors[0]), "B": _rgb(team_colors[1])}
    allow_pale = any(min(color) > 160 and max(color) - min(color) < 50 for color in colors.values())
    team_votes: dict[int, Counter] = {}
    previous_scene = None
    track_offset = 0
    last_track_id = 0
    batch, counts = [], Counter()
    ball_observed = 0
    processed = 0
    try:
        for source_frame in range(start_frame, end_frame):
            if cancelled():
                raise AnalysisCancelled()
            ok, frame = cap.read()
            if not ok:
                break
            if (source_frame - start_frame) % stride:
                continue
            h, w = frame.shape[:2]
            if w > params["max_width"]:
                ratio = params["max_width"] / w
                frame = cv2.resize(frame, (round(w * ratio), round(h * ratio)))
                h, w = frame.shape[:2]
            scene = scene_signature(frame)
            cut = previous_scene is not None and is_hard_cut(previous_scene, scene)
            previous_scene = scene
            if cut:
                tracker.reset()
                track_offset = last_track_id
                team_votes.clear()
                ball_memory = BallMemory(params["missing_ball_grace_frames"])
                possession = PossessionState(params["possession_distance_fraction"],
                                             params["confirmation_frames"], params["missing_ball_grace_frames"])
            threshold = min(params["player_confidence"], params["ball_confidence"])
            result = model.predict(frame, conf=threshold, imgsz=params["image_size"], device=device, verbose=False)[0]
            players, candidates = [], []
            boxes = result.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    label = names.get(int(boxes.cls[i]), "")
                    confidence = float(boxes.conf[i])
                    box = tuple(map(int, boxes.xyxy[i].tolist()))
                    if label in ("ball", "sports ball") and confidence >= params["ball_confidence"]:
                        candidates.append({"x": (box[0]+box[2])/2, "y": (box[1]+box[3])/2,
                                           "confidence": confidence, "box": box})
                # ByteTrack handles people only. Its track thresholds would discard many
                # weak, small ball detections; those stay in the raw detector output.
                cpu_boxes = boxes.cpu().numpy()
                person_mask = np.array([names.get(int(cls), "") in ("red_team", "white_team", "person")
                                        and float(conf) >= params["player_confidence"]
                                        for cls, conf in zip(cpu_boxes.cls, cpu_boxes.conf)], dtype=bool)
                for tracked in tracker.update(cpu_boxes[person_mask], frame):
                    x1, y1, x2, y2, tid, confidence, class_id = tracked[:7]
                    box = tuple(map(int, (x1, y1, x2, y2)))
                    track_id = int(tid) + track_offset
                    last_track_id = max(last_track_id, track_id)
                    label = names.get(int(class_id), "person")
                    color = _jersey_rgb(frame, box, allow_pale)
                    team = classify_team(color, colors, params["team_color_distance"])
                    votes = team_votes.setdefault(track_id, Counter())
                    if team:
                        votes[team] += 1
                    if votes and votes.most_common(1)[0][1] >= 3:
                        team = votes.most_common(1)[0][0]
                    players.append({"track_id": track_id, "team": team, "class": label,
                                    "confidence": round(float(confidence), 4), "box": box,
                                    "foot_x": (box[0]+box[2])/2, "foot_y": box[3]})
            ball = ball_memory.update(processed, candidates, w, h, model_id)
            if ball["status"] == "observed":
                ball_observed += 1
            state, reason = possession.update(ball, players, w, h, params["ball_association_confidence"])
            if cut and state == "unknown":
                reason = "camera_cut"
            counts[state] += 1
            for player in players:
                x1, y1, x2, y2 = player["box"]
                color = (55, 218, 128) if player["team"] == "A" else (239, 176, 70) if player["team"] == "B" else (150, 160, 174)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{player['team'] or '?'} #{player['track_id']}", (x1, max(20, y1-5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            if ball["x"] is not None:
                cv2.circle(frame, (round(ball["x"]), round(ball["y"])), 12,
                           (0, 250, 250) if ball["status"] == "observed" else (100, 150, 170), 2)
            cv2.rectangle(frame, (0, 0), (min(w, 540), 50), (11, 26, 36), -1)
            cv2.putText(frame, f"Possession: {state} | Ball: {ball['status']}", (14, 33),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 250, 250), 2)
            if writer is None:
                writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps / stride, (w, h))
                if not writer.isOpened():
                    raise RuntimeError("Could not create annotated video")
            writer.write(frame)
            batch.append({"frame_number": source_frame, "time_seconds": round(source_frame/fps, 3),
                          "ball_status": ball["status"], "ball_x": ball["x"], "ball_y": ball["y"],
                          "ball_confidence": ball["confidence"], "ball_source": ball["source"],
                          "ball_candidate_count": ball["candidate_count"],
                          "ball_rejection_reason": ball["rejection_reason"], "possession": state,
                          "possession_reason": reason,
                          "players": [{key: value for key, value in p.items() if key not in ("foot_x", "foot_y")}
                                      for p in players]})
            processed += 1
            if len(batch) >= 20:
                progress(batch, processed, total)
                batch = []
        if batch:
            progress(batch, processed, total)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if processed == 0:
        raise ValueError("No frames were processed")
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(raw_path),
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                        "-movflags", "+faststart", str(final_path)],
                       check=True, capture_output=True, timeout=max(60, min(1800, processed)))
        raw_path.unlink(missing_ok=True)
    except (subprocess.SubprocessError, OSError):
        final_path = raw_path
    return {"processed_frames": processed, "ball_observed_frames": ball_observed,
            "possession_counts": dict(counts), "annotated_path": str(final_path),
            "model": model_id, "start_seconds": start, "end_seconds": end,
            "limitations": ["Team colors are estimates until reviewed", "Predicted ball positions are distinct from observed detections",
                            "Possession has no validated ground truth"]}
