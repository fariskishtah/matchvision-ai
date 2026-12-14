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
from .overhead import player_proposals
from .aerial_ball import AerialBallEvidence
from .ball_recovery import Blob, MOTION_SOURCES, confirm_close_release
from .jersey_numbers import NumberReader
from .overlay import ball_label as overlay_ball_label, draw_overlay, team_colors as overlay_team_colors

# A checkpoint is written after each finished video segment, so an interrupted
# full-match run resumes from the last completed segment.
SEGMENT_SAMPLES = 1500
NON_PLAY_PITCH = .12
CONTROL_REASONS = frozenset({"near_player", "confirmed_near_player"})
BALL_LABELS = frozenset({"ball", "sports ball"})
PLAYER_LABELS = frozenset({"red_team", "white_team", "person", "player", "goalkeeper", "goalkeepers"})
REFEREE_LABELS = frozenset({"referee", "referees"})
KIT_SAMPLES = 48
GRASS_KIT_DISTANCE = 15.0


def player_class_ids(names: dict[int, str]) -> list[int]:
    """Detector classes that are tracked as players (referees and balls are not)."""
    return sorted(index for index, label in names.items() if label in PLAYER_LABELS)


def merge_ball_candidates(candidates: list[dict], radius: float) -> list[dict]:
    """One candidate per place: two detectors firing on the same ball keep the stronger box."""
    merged: list[dict] = []
    for item in sorted(candidates, key=lambda c: -c["confidence"]):
        if all(math.hypot(item["x"] - kept["x"], item["y"] - kept["y"]) > radius for kept in merged):
            merged.append(item)
    return merged


def player_mask(classes, confidences, names: dict[int, str], threshold: float) -> np.ndarray:
    return np.array([names.get(int(cls), "") in PLAYER_LABELS and float(conf) >= threshold
                     for cls, conf in zip(classes, confidences)], dtype=bool)


def looks_like_player_head(candidate: dict, players: list[dict], frame_height: int) -> bool:
    """Reject weak, head-sized detections centered on a clearly detected person."""
    if candidate["confidence"] >= .6:
        return False
    left, top, right, bottom = candidate["box"]
    candidate_size = max(right - left, bottom - top)
    for player in players:
        if (player["confidence"] or 0) < .7:
            continue
        left, top, right, bottom = player["box"]
        height = bottom - top
        if height < frame_height * .12 or not .08 * height <= candidate_size <= .18 * height:
            continue
        middle = (left + right) / 2
        if abs(candidate["x"] - middle) <= .32 * (right - left) and top <= candidate["y"] <= top + .11 * height:
            return True
    return False


def looks_like_player_shirt(candidate: dict, players: list[dict]) -> bool:
    """Reject a shirt-sized detection on a player's chest. In blurred SD footage a white shirt
    reads as a ball; a real ball in front of a torso is rare and much smaller (under .3 of the
    player's height on the reference frames, the shirt detections are .4 and up)."""
    left, top, right, bottom = candidate["box"]
    candidate_size = max(right - left, bottom - top)
    for player in players:
        x1, y1, x2, y2 = player["box"]
        width, height = x2 - x1, y2 - y1
        if height <= 0 or candidate_size < .3 * height:
            continue
        if x1 + .2 * width <= candidate["x"] <= x2 - .2 * width and y1 + .1 * height <= candidate["y"] <= y1 + .55 * height:
            return True
    return False


class AnalysisCancelled(Exception):
    pass


def _rgb(hex_color: str) -> np.ndarray:
    value = hex_color.lstrip("#")
    if len(value) != 6:
        raise ValueError("Team color must be a six-digit hex value")
    return np.array([int(value[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def _torso(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]
    x1, x2, y1, y2 = max(0, x1), min(w, x2), max(0, y1), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 16:
        return None
    crop = frame[y1 + (y2-y1)//5:y1 + (y2-y1)//2,
                 x1 + (x2-x1)//4:x2 - (x2-x1)//4]
    return crop if crop.size else None


def _jersey_rgb(frame: np.ndarray, box: tuple[int, int, int, int], allow_pale: bool = False) -> np.ndarray | None:
    crop = _torso(frame, box)
    if crop is None:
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


def _kit_rgb(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """Shirt colour for kit learning: the larger of the pale-fabric and the coloured-fabric pixels.
    A few saturated pixels (skin, shorts, pitch at the edge) must not stand in for a white shirt."""
    crop = _torso(frame, box)
    if crop is None:
        return None
    pixels = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).reshape(-1, 3)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    green = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 40)
    saturated = pixels[~green & (hsv[:, 1] >= 60)]
    pale = pixels[~green & (hsv[:, 1] < 45) & (hsv[:, 2] >= 140)]
    selected = pale if len(pale) >= len(saturated) else saturated
    return np.median(selected, axis=0) if len(selected) >= 10 else None


def classify_team(color: np.ndarray | None, colors: dict[str, np.ndarray], gap: float) -> str | None:
    if color is None:
        return None
    distances = {team: float(np.linalg.norm(color - prototype)) for team, prototype in colors.items()}
    ordered = sorted(distances, key=distances.get)
    if distances[ordered[0]] > 110 or distances[ordered[1]] - distances[ordered[0]] < gap:
        return None
    return ordered[0]


def kit_team(frame: np.ndarray, box: tuple[int, int, int, int], colors: dict[str, np.ndarray],
             allow_pale: bool, gap: float) -> str | None:
    """Team from one torso crop. A mostly pale torso belongs to the pale kit first:
    coloured stripes or trim on a white shirt must not outvote the shirt itself."""
    if allow_pale:
        pale = _pale_team(frame, box, colors)
        if pale is not None:
            return pale
    return classify_team(_jersey_rgb(frame, box, allow_pale), colors, gap)


def _pale_team(frame: np.ndarray, box: tuple[int, int, int, int], colors: dict[str, np.ndarray]) -> str | None:
    """A light kit needs sustained torso coverage, even if a logo is saturated."""
    options = [team for team, color in colors.items() if min(color) > 160 and np.ptp(color) < 50]
    if len(options) != 1:
        return None
    crop = _torso(frame, box)
    if crop is None:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    pale = (hsv[..., 1] <= 58) & (hsv[..., 2] >= 108)
    if float(pale.mean()) < .5:
        return None
    # Exclude narrow bright stripes and sleeve edges by checking both torso halves.
    left, right = np.array_split(pale, 2, axis=1)
    return options[0] if min(float(left.mean()), float(right.mean())) >= .34 else None


def _hex(rgb: np.ndarray) -> str:
    return "#" + "".join(f"{int(round(max(0, min(255, v)))):02x}" for v in rgb)


def box_iou(a: tuple, b: tuple) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, right - left) * max(0, bottom - top)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0


def cluster_kits(samples: list[np.ndarray], user_colors: dict[str, np.ndarray],
                 grass: np.ndarray | None = None) -> dict | None:
    """Two team kits (and an optional third, referee-like kit) from torso colours.

    The two biggest colour groups are the teams. Each is matched to the side whose
    upload colour is nearer, so a correct upload colour keeps its letter. Returns
    None when the groups are too small or too alike to trust."""
    if len(samples) < 24:
        return None
    from sklearn.cluster import KMeans
    rgb = np.array(samples, dtype=np.float32)
    lab = cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    labels = KMeans(n_clusters=3, n_init=8, random_state=0).fit_predict(lab)
    groups = sorted(range(3), key=lambda k: -int((labels == k).sum()))
    sizes = [int((labels == k).sum()) for k in groups]
    if sizes[1] < .15 * len(samples):
        return None
    centres = [np.median(rgb[labels == k], axis=0) for k in groups]
    lab_centres = [np.median(lab[labels == k], axis=0) for k in groups]
    if float(np.linalg.norm(lab_centres[0] - lab_centres[1])) < 25:
        return None
    if grass is not None:
        # Small, blurred players in old footage give torso crops that are mostly pitch. A "kit"
        # that is really grass would pull one whole team onto the other kit, so keep the user's colours.
        grass_lab = cv2.cvtColor(np.clip(grass, 0, 255).reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(3).astype(float)
        if min(float(np.linalg.norm(lab_centres[i] - grass_lab)) for i in (0, 1)) < GRASS_KIT_DISTANCE:
            return None
    first, second = centres[0], centres[1]
    keep = (np.linalg.norm(first - user_colors["A"]) + np.linalg.norm(second - user_colors["B"])
            <= np.linalg.norm(first - user_colors["B"]) + np.linalg.norm(second - user_colors["A"]))
    teams = {"A": first, "B": second} if keep else {"A": second, "B": first}
    third = centres[2] if sizes[2] >= .04 * len(samples) and min(
        float(np.linalg.norm(lab_centres[2] - lab_centres[0])), float(np.linalg.norm(lab_centres[2] - lab_centres[1]))) >= 30 else None
    return {"teams": teams, "other": third}


def learn_kits(video: Path, start_frame: int, end_frame: int, detector, classes, names: dict[int, str],
               params: dict, device: str, user_colors: dict[str, np.ndarray]) -> dict | None:
    """Sample frames across the analysed range and learn the two team kits without user input."""
    cap = cv2.VideoCapture(str(video))
    samples: list[np.ndarray] = []
    grass_pixels: list[np.ndarray] = []
    try:
        for index in np.linspace(start_frame, max(start_frame, end_frame - 1), KIT_SAMPLES).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            if w > params["max_width"]:
                ratio = params["max_width"] / w
                frame = cv2.resize(frame, (round(w * ratio), round(h * ratio)))
                h, w = frame.shape[:2]
            if pitch_fraction(frame) < NON_PLAY_PITCH:
                continue
            small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            green = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 50) & (hsv[..., 2] >= 40)
            if green.any():
                grass_pixels.append(np.median(small[green][:, ::-1].astype(float), axis=0))
            boxes = detector.predict(frame, conf=max(.35, params["player_confidence"]), classes=classes,
                                     imgsz=params.get("player_image_size", params["image_size"]),
                                     device=device, verbose=False)[0].boxes.cpu().numpy()
            for cls, xyxy in zip(boxes.cls, boxes.xyxy):
                if names.get(int(cls), "") not in PLAYER_LABELS:
                    continue
                box = tuple(map(int, xyxy.tolist()))
                if box[3] - box[1] < h * .04:
                    continue
                color = _kit_rgb(frame, box)
                if color is not None:
                    samples.append(color)
    finally:
        cap.release()
    kits = cluster_kits(samples, user_colors, np.median(grass_pixels, axis=0) if grass_pixels else None)
    if kits is not None:
        kits["samples"] = len(samples)
    return kits


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(rgb, 0, 255).reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(3).astype(float)


def learned_team(frame: np.ndarray, box: tuple[int, int, int, int], kits: dict[str, np.ndarray],
                 other: np.ndarray | None = None) -> str | None:
    """Nearest learned kit, measured the same way the kits were learned. Someone nearer the third
    kit (usually the referee's) than to either team kit belongs to neither team."""
    color = _kit_rgb(frame, box)
    if color is None:
        return None
    lab = _lab(color)
    distances = sorted((float(np.linalg.norm(lab - _lab(kit))), team) for team, kit in kits.items())
    (best, team), (second, _) = distances[0], distances[1]
    if other is not None and float(np.linalg.norm(lab - _lab(other))) < best:
        return None
    return team if best < 62 and second - best > 8 else None


class RefereeEvidence:
    """A track is the referee when the referee class or the referee kit keeps matching it."""
    def __init__(self):
        self.recent: dict[int, deque[bool]] = {}

    def update(self, track_id: int, hit: bool | None) -> bool:
        """hit None means no referee check ran on this sample: the track keeps its last verdict."""
        votes = self.recent.setdefault(track_id, deque(maxlen=10))
        if hit is not None:
            votes.append(hit)
        return sum(votes) >= 2 and sum(votes) >= .5 * len(votes)

    def clear(self) -> None:
        self.recent.clear()


class TeamEvidence:
    def __init__(self):
        self.recent: deque[tuple[float, str | None]] = deque(maxlen=150)

    def update(self, now: float, sample: str | None) -> str | None:
        self.recent.append((now, sample))
        while self.recent and now - self.recent[0][0] > .8:
            self.recent.popleft()
        votes = Counter(value for _, value in self.recent if value is not None)
        if sample is None:
            recent_votes = {value for time, value in self.recent if now - time <= .32 and value is not None}
            if len(recent_votes) == 1:
                candidate = next(iter(recent_votes))
                return candidate if votes[candidate] >= 2 and votes[candidate] >= .75 * votes.total() else None
            return None
        if votes.total() >= 3 and votes[sample] < .4 * votes.total():
            return None
        return sample


class BallMemory:
    def __init__(self, max_gap: int = 3, reacquire_single: float = .6, reacquire_pair: float = .3):
        self.observed: deque[tuple[int, float, float]] = deque(maxlen=2)
        self.max_gap = max_gap
        # After a long gap a new track needs one very confident box or two agreeing boxes.
        self.reacquire_single = reacquire_single
        self.reacquire_pair = reacquire_pair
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
                    if item["confidence"] >= self.reacquire_single
                    or (previous is not None and frame_index == previous[0] + 1
                        and item["confidence"] >= self.reacquire_pair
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
                    return {**chosen, "status": "observed", "source": chosen.get("source", source),
                            "candidate_count": len(candidates), "rejection_reason": None}
                reason = "candidate_below_association_floor"
            else:
                reason = "candidate_outside_motion_gate"
                if gap is not None and gap > max(6, self.max_gap):
                    best = max(candidates, key=lambda item: item["confidence"])
                    self.provisional = ((frame_index, best["x"], best["y"])
                                        if best["confidence"] >= self.reacquire_pair else None)
                    reason = "awaiting_reacquisition_evidence"
            return {"x": None, "y": None, "confidence": max(item["confidence"] for item in candidates),
                    "status": "unreliable_candidate", "source": source,
                    "candidate_count": len(candidates), "rejection_reason": reason}
        self.provisional = None
        if (prediction is not None and gap is not None and 0 < gap <= self.max_gap
                and 0 <= prediction[0] < width and 0 <= prediction[1] < height):
            return {"x": prediction[0], "y": prediction[1], "confidence": None,
                    "status": "predicted", "source": "temporal_extrapolation",
                    "candidate_count": 0, "rejection_reason": None}
        return {"x": None, "y": None, "confidence": None, "status": "unknown",
                "source": None, "candidate_count": 0, "rejection_reason": None}


class PossessionState:
    def __init__(self, distance_fraction: float, confirmation_frames: int, grace_frames: int,
                 overhead: bool = False, temporal: bool = False):
        self.temporal = temporal
        self.distance_fraction = distance_fraction
        self.confirmation_frames = confirmation_frames
        self.grace_frames = grace_frames
        self.current = "unknown"
        self.candidate = None
        self.count = 0
        self.missing = 0
        self.overhead = overhead
        self.controller = None
        self.pending_controller = None

    def update(self, ball: dict, players: list[dict], width: int, height: int,
               min_confidence: float) -> tuple[str, str]:
        if ball["status"] != "observed" or (ball["confidence"] or 0) < min_confidence:
            self.missing += 1
            controller_visible = any(p.get("track_id") == self.controller and p["team"] == self.current
                                     for p in players)
            if (self.current in ("A", "B") and self.missing <= self.grace_frames
                    and controller_visible and not self.overhead):
                return self.current, "brief_ball_gap"
            if (not self.overhead and self.missing == 1 and self.grace_frames > 0
                    and self.candidate in ("A", "B") and self.pending_controller is not None
                    and ball["status"] == "predicted"):
                for player in players:
                    box = player.get("box")
                    if player.get("track_id") == self.pending_controller and player["team"] == self.candidate and box:
                        left, top, right, bottom = box
                        if (bottom - top >= height * .42 and left <= ball["x"] <= right
                                and abs(ball["y"] - bottom) < (bottom - top) * .25):
                            return "unknown", "pending_confirmation_through_gap"
            self.current, self.candidate, self.count = "unknown", None, 0
            return "unknown", "ball_not_confidently_observed"
        self.missing = 0
        maximum = self.distance_fraction * math.hypot(width, height)
        if self.overhead:
            maximum = min(maximum, width * .014)

        def distance(player: dict) -> float:
            horizontal = abs(ball["x"] - player["foot_x"])
            box = player.get("box")
            if not self.overhead and box and box[3] - box[1] >= height * .42:
                # On close-ups the foot can be well to the side of the box center.
                horizontal = max(0, horizontal - (box[2] - box[0]) * .28)
            return math.hypot(horizontal, ball["y"] - player["foot_y"])

        nearby = sorted(((distance(p), p)
                         for p in players if self.overhead or self.temporal or p["team"] in ("A", "B")), key=lambda pair: pair[0])
        def plausible(distance: float, player: dict) -> bool:
            box = player.get("box")
            if not self.temporal or self.overhead or not box or box[3] - box[1] >= height * .42:
                return distance <= maximum
            return distance <= min(maximum, (box[3] - box[1]) * .53)

        nearby = [(distance, player) for distance, player in nearby if plausible(distance, player)]
        if not nearby:
            self.current, self.candidate, self.count = "unknown", None, 0
            return "unknown", "no_nearby_verified_team"
        observed = nearby[0][1]["team"]
        if observed is None:
            self.current, self.candidate, self.count = "unknown", None, 0
            return "unknown", "nearest_player_team_unknown"
        opponent = next((distance for distance, player in nearby if player["team"] != observed and (not self.temporal or player["team"] is not None)), None)
        if opponent is not None and opponent - nearby[0][0] < maximum * 0.15:
            self.current, self.candidate, self.count = "contested", None, 0
            return "contested", "opposing_players_near_ball"
        if observed == self.current:
            self.controller = nearby[0][1].get("track_id")
            self.candidate, self.count = None, 0
            return self.current, "near_player"
        next_controller = nearby[0][1].get("track_id")
        self.count = self.count + 1 if self.candidate == observed and self.pending_controller == next_controller else 1
        self.candidate = observed
        self.pending_controller = next_controller
        if self.count >= self.confirmation_frames:
            self.controller = next_controller
            self.current, self.candidate, self.count = observed, None, 0
            return observed, "confirmed_near_player"
        self.current = "unknown"
        return "unknown", "awaiting_confirmation"


def scene_signature(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(histogram, histogram, alpha=1, norm_type=cv2.NORM_L1)
    return small, histogram


def is_hard_cut(previous: tuple[np.ndarray, np.ndarray], current: tuple[np.ndarray, np.ndarray]) -> bool:
    return (float(cv2.absdiff(previous[0], current[0]).mean()) > 47
            and cv2.compareHist(previous[1], current[1], cv2.HISTCMP_BHATTACHARYYA) > .55)


def _sampled_frames(capture, start: int, end: int, stride: int, cancelled: Callable[[], bool]):
    pending = None
    for frame_number in range(start, end):
        if cancelled():
            raise AnalysisCancelled()
        ok, frame = capture.read()
        if not ok:
            break
        if (frame_number - start) % stride:
            continue
        if pending is not None:
            yield pending[0], pending[1], frame
        pending = frame_number, frame
    if pending is not None:
        yield pending[0], pending[1], None


GRASS_COLUMNS = 64


def grass_top(frame: np.ndarray) -> list[int] | None:
    """Pixel row where the grass starts in each of GRASS_COLUMNS columns (None: too little grass).
    A player in front of the far touchline hides grass, so each column takes the highest edge
    among its neighbours; kits or logos that read as grass only make the line more lenient."""
    height = frame.shape[0]
    small = cv2.resize(frame, (GRASS_COLUMNS * 3, 108), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 50) & (hsv[..., 2] >= 40)).astype(np.float32)
    if green.mean() < NON_PLAY_PITCH:
        return None
    columns = green.reshape(108, GRASS_COLUMNS, 3).mean(axis=2)
    runs = np.stack([columns[y:y + 4].mean(axis=0) for y in range(105)])
    top = np.full(GRASS_COLUMNS, 108.0)
    for column in range(GRASS_COLUMNS):
        rows = np.nonzero((runs[:, column] >= .5) & (columns[:105, column] >= .5))[0]
        if len(rows):
            top[column] = rows[0]
    edge = [top[max(0, c - 3):c + 4].min() for c in range(GRASS_COLUMNS)]
    return [int(round(value * height / 108)) for value in edge]


def above_grass(candidate: dict, top: list[int] | None, width: int, height: int) -> bool:
    """A ball candidate clearly above the grass edge: stands, advertising boards or a steward's vest."""
    if top is None:
        return False
    column = min(GRASS_COLUMNS - 1, max(0, int(candidate["x"] * GRASS_COLUMNS / width)))
    return candidate["y"] < top[column] - max(8.0, .012 * height)


def pitch_fraction(frame: np.ndarray) -> float:
    """Share of grass-colored pixels. Studio, crowd and graphics views have very little."""
    small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 50) & (hsv[..., 2] >= 40)
    return float(green.mean())


def _encode(raw: Path, final: Path, timeout: int) -> Path:
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(raw),
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(final)],
                       check=True, capture_output=True, timeout=timeout)
        raw.unlink(missing_ok=True)
        return final
    except (subprocess.SubprocessError, OSError):
        final.unlink(missing_ok=True)
        return raw


def concat_segments(segments: list[Path], destination: Path) -> Path:
    """Join finished segments without re-encoding when they share a codec."""
    if len(segments) == 1:
        segments[0].replace(destination)
        return destination
    listing = destination.with_suffix(".txt")
    listing.write_text("".join(f"file '{path.resolve()}'\n" for path in segments))
    try:
        for codec in (["-c", "copy"], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p"]):
            try:
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0",
                                "-i", str(listing), *codec, "-movflags", "+faststart", str(destination)],
                               check=True, capture_output=True, timeout=3600)
                for path in segments:
                    path.unlink(missing_ok=True)
                return destination
            except (subprocess.SubprocessError, OSError):
                destination.unlink(missing_ok=True)
        raise RuntimeError("Could not join annotated video segments")
    finally:
        listing.unlink(missing_ok=True)


def _motion_observation(blob: Blob, source: str, candidate_count: int) -> dict:
    return {"x": float(blob.x), "y": float(blob.y), "status": "observed", "confidence": None,
            "source": source, "candidate_count": candidate_count, "rejection_reason": None}


def analyze_match(video: Path, output_dir: Path, params: dict, team_colors: tuple[str, str],
                  progress: Callable[..., None], cancelled: Callable[[], bool],
                  resume: dict | None = None) -> dict:
    """Stream sampled frames, write evidence in batches and checkpoint per video segment.

    ``progress(rows, processed, total, checkpoint)`` must persist rows and the
    optional checkpoint atomically. A resumed run starts at ``resume['next_frame']``
    with fresh tracker state, exactly like a camera cut.
    """
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes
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
    # Players can come from a kit-independent person detector while the primary
    # model keeps finding the ball. Older jobs without player_model are unchanged.
    player_model_id = params.get("player_model") or model_id
    if params.get("camera_view") == "overhead_sunlit":
        player_model_id = model_id
    if player_model_id != model_id:
        player_info = MODELS[player_model_id]
        if not player_info["path"].is_file():
            raise FileNotFoundError(f"Model {player_model_id} is not installed: {player_info['path']}")
        player_model = YOLO(str(player_info["path"]))
        player_names = {int(k): str(v).lower() for k, v in player_model.names.items()}
        player_classes = player_class_ids(player_names)
        if not player_classes:
            raise ValueError(f"Model {player_model_id} has no player or person class")
    else:
        player_model, player_names, player_classes = None, names, None
    referee_ids = sorted(i for i, label in names.items() if label in REFEREE_LABELS)
    referee_model, referee_model_ids = None, []
    if params.get("referee_model") and params.get("camera_view") != "overhead_sunlit":
        info = MODELS[params["referee_model"]]
        if info["path"].is_file():
            referee_model = YOLO(str(info["path"]))
            referee_model_ids = [i for i, n in referee_model.names.items() if str(n).lower() in REFEREE_LABELS]
    ball_only = sorted(i for i, label in names.items() if label in BALL_LABELS)
    ball_classes = ball_only + referee_ids if player_model else None
    # The person detector's own ball class is a second ball source at no extra inference cost
    # (it already runs every sample). Its scores are discounted so it can extend a ball track but
    # rarely start one alone: on its own it fires on knees and sponsors in close-ups.
    # Jobs without player_ball_weight keep one source.
    player_ball_weight = float(params.get("player_ball_weight", 0)) if player_model is not None else 0.0
    player_ball_classes = (sorted(i for i, label in player_names.items() if label in BALL_LABELS)
                           if player_ball_weight > 0 else [])
    tracker_file = params.get("tracker", "bytetrack_small_ball")
    tracker_config = yaml.safe_load((ROOT / f"configs/{tracker_file}.yaml").read_text())
    if tracker_config["tracker_type"] == "botsort":
        from ultralytics.trackers.bot_sort import BOTSORT
        tracker = BOTSORT(SimpleNamespace(**tracker_config))
    else:
        tracker = BYTETracker(SimpleNamespace(**tracker_config))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("Video decoder could not open the upload")
    fps = cap.get(cv2.CAP_PROP_FPS)
    start = float(params.get("start_seconds", 0))
    end = float(params["end_seconds"])
    stride = int(params["frame_stride"])
    sample_seconds = stride / fps
    overhead = params.get("camera_view") == "overhead_sunlit"
    filter_player_heads = not overhead and int(params.get("pipeline_version", "8")) >= 8
    # Version 10 keeps every plausible candidate so the whole stretch can be tracked with hindsight.
    track_offline = not overhead and int(params.get("pipeline_version", "8")) >= 10
    temporal = params.get("cv_evidence_mode") == "temporal"
    aerial_ball = AerialBallEvidence() if overhead else None
    release_anchor: Blob | None = None
    pending_release: Blob | None = None
    start_frame, end_frame = int(start * fps), int(end * fps)
    total = max(1, math.ceil((end_frame - start_frame) / stride))
    resume = resume or {}
    first_frame = int(resume.get("next_frame", start_frame))
    segment_index = int(resume.get("segment", 0))
    processed = int(resume.get("processed", 0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    segment_dir = output_dir / "segments"
    segment_dir.mkdir(exist_ok=True)
    # Anything after the last checkpoint is incomplete and is rebuilt.
    for leftover in segment_dir.glob("*"):
        if not leftover.name.startswith("segment_") or int(leftover.name[8:13]) >= segment_index:
            leftover.unlink(missing_ok=True)
    final_path = output_dir / "annotated.mp4"
    writer = None
    segment_raw = None
    segment_count = 0
    ball_memory = BallMemory(params["missing_ball_grace_frames"])
    possession = PossessionState(params["possession_distance_fraction"],
                                 params["confirmation_frames"], params["missing_ball_grace_frames"], overhead, temporal)
    colors = {"A": _rgb(team_colors[0]), "B": _rgb(team_colors[1])}
    kits = None
    if params.get("auto_kits") and not overhead:
        detector = player_model or model
        kits = learn_kits(video, start_frame, end_frame, detector, player_classes, player_names if player_model else names,
                          params, device, colors)
        if kits is not None:
            colors = dict(kits["teams"])
            team_colors = (_hex(colors["A"]), _hex(colors["B"]))
    other_kit = kits["other"] if kits else None
    referees = RefereeEvidence()
    draw_colors = overlay_team_colors(*team_colors)
    allow_pale = any(min(color) > 160 and max(color) - min(color) < 50 for color in colors.values())
    numbers = NumberReader(enabled=params.get("read_numbers", True) and not overhead)
    team_votes: dict[int, deque] = {}
    recent_close_kit: dict[int, deque[tuple[int, str | None]]] = {}
    temporal_team_evidence: dict[int, TeamEvidence] = {}
    previous_scene = None
    last_track_id = int(resume.get("last_track_id", 0))
    track_offset = last_track_id
    batch = []
    non_play_frames = 0
    frame_size = None

    def close_segment(next_frame: int) -> None:
        nonlocal writer, segment_raw, segment_index, segment_count, batch
        if writer is None:
            return
        writer.release()
        writer = None
        _encode(segment_raw, segment_dir / f"segment_{segment_index:05d}.mp4", timeout=600)
        segment_index += 1
        segment_count = 0
        progress(batch, processed, total, {"next_frame": next_frame, "segment": segment_index,
                                           "processed": processed, "last_track_id": last_track_id})
        batch = []

    def reset_scene() -> None:
        nonlocal track_offset, ball_memory, release_anchor, pending_release, aerial_ball, possession
        tracker.reset()
        track_offset = last_track_id
        team_votes.clear()
        temporal_team_evidence.clear()
        recent_close_kit.clear()
        referees.clear()
        numbers.reset()
        ball_memory = BallMemory(params["missing_ball_grace_frames"])
        release_anchor = pending_release = None
        if overhead:
            aerial_ball = AerialBallEvidence()
        possession = PossessionState(params["possession_distance_fraction"],
                                     params["confirmation_frames"], params["missing_ball_grace_frames"], overhead, temporal)

    try:
        for source_frame, frame, following in _sampled_frames(cap, first_frame, end_frame, stride, cancelled):
            h, w = frame.shape[:2]
            if w > params["max_width"]:
                ratio = params["max_width"] / w
                frame = cv2.resize(frame, (round(w * ratio), round(h * ratio)))
                h, w = frame.shape[:2]
            frame_size = [w, h]
            scene = scene_signature(frame)
            cut = previous_scene is not None and is_hard_cut(previous_scene, scene)
            previous_scene = scene
            if cut:
                reset_scene()
            play_state = "live" if overhead or pitch_fraction(frame) >= NON_PLAY_PITCH else "non_play"
            players, candidates = [], []
            track_candidates = None
            controller = None
            if play_state == "non_play":
                # Studio, crowd and graphics views: no detector pass, no possession.
                non_play_frames += 1
                if not cut and (batch[-1]["play_state"] if batch else "live") == "live":
                    reset_scene()
                ball = {"x": None, "y": None, "confidence": None, "status": "unknown", "source": None,
                        "candidate_count": 0, "rejection_reason": None}
                state, reason = "unknown", "non_play_view"
                release_anchor = pending_release = None
            else:
                threshold = min(params["player_confidence"], params["ball_confidence"])
                result = model.predict(frame, conf=threshold, imgsz=params["image_size"], classes=ball_classes,
                                       device=device, verbose=False)[0]
                boxes = result.boxes
                overhead_players = player_proposals(frame, colors, params.get("overhead_right_exclusion", 0)) if overhead else []
                referee_boxes = []
                referee_checked = bool(referee_ids)
                if referee_model is not None and processed % 2 == 0:
                    referee_checked = True
                    for xyxy in referee_model.predict(frame, imgsz=960, conf=.5, classes=referee_model_ids,
                                                      device=device, verbose=False)[0].boxes.xyxy.tolist():
                        referee_boxes.append(tuple(map(int, xyxy)))
                if boxes is not None:
                    for i in range(len(boxes)):
                        label = names.get(int(boxes.cls[i]), "")
                        if label in REFEREE_LABELS and float(boxes.conf[i]) >= .3:
                            referee_boxes.append(tuple(map(int, boxes.xyxy[i].tolist())))
                            continue
                        confidence = float(boxes.conf[i])
                        box = tuple(map(int, boxes.xyxy[i].tolist()))
                        ball_size = max(box[2] - box[0], box[3] - box[1])
                        plausible_overhead_ball = not overhead or (ball_size <= w * .009 and (box[0] + box[2]) / 2 < w * (1 - params.get("overhead_right_exclusion", 0)))
                        if label in BALL_LABELS and confidence >= params["ball_confidence"] and plausible_overhead_ball:
                            candidates.append({"x": (box[0]+box[2])/2, "y": (box[1]+box[3])/2,
                                               "confidence": confidence, "box": box, "source": model_id})
                    # ByteTrack handles people only. Its track thresholds would discard many
                    # weak, small ball detections; those stay in the raw detector output.
                    if player_model is not None:
                        player_result = player_model.predict(
                            frame, conf=min(params["player_confidence"], params["ball_confidence"] / player_ball_weight)
                            if player_ball_classes
                            else params["player_confidence"], classes=player_classes + player_ball_classes,
                            imgsz=params.get("player_image_size", params["image_size"]), device=device, verbose=False)[0]
                        cpu_boxes = player_result.boxes.cpu().numpy()
                        for cls, confidence, xyxy in zip(cpu_boxes.cls, cpu_boxes.conf, cpu_boxes.xyxy):
                            weighted = float(confidence) * player_ball_weight
                            if int(cls) in player_ball_classes and weighted >= params["ball_confidence"]:
                                box = tuple(map(int, xyxy.tolist()))
                                candidates.append({"x": (box[0]+box[2])/2, "y": (box[1]+box[3])/2,
                                                   "confidence": weighted, "box": box, "source": player_model_id})
                        candidates = merge_ball_candidates(candidates, max(12.0, w * .006))
                    else:
                        cpu_boxes = boxes.cpu().numpy()
                    tracking_boxes = cpu_boxes[player_mask(cpu_boxes.cls, cpu_boxes.conf, player_names,
                                                           params["player_confidence"])]
                    if overhead:
                        data = np.array([item["box"] + [0.8 if item["support"] else 0.55, 0]
                                         for item in overhead_players], dtype=np.float32).reshape(-1, 6)
                        tracking_boxes = Boxes(data, (h, w))
                    for tracked in tracker.update(tracking_boxes, frame):
                        x1, y1, x2, y2, tid, confidence, class_id = tracked[:7]
                        box = tuple(map(int, (x1, y1, x2, y2)))
                        track_id = int(tid) + track_offset
                        last_track_id = max(last_track_id, track_id)
                        label = "person" if overhead else player_names.get(int(class_id), "person")
                        if overhead:
                            evidence = overhead_players[int(tracked[7])]
                            team = evidence["team"]
                        else:
                            team = (learned_team(frame, box, colors, other_kit) if kits is not None
                                    else kit_team(frame, box, colors, allow_pale, params["team_color_distance"]))
                        if label in ("goalkeeper", "goalkeepers"):
                            team = None
                        elif temporal and not overhead:
                            if track_id not in temporal_team_evidence:
                                temporal_team_evidence[track_id] = TeamEvidence()
                            team = temporal_team_evidence[track_id].update(source_frame / fps, team)
                        else:
                            read = team
                            history = team_votes.setdefault(track_id, deque(maxlen=15))
                            if team:
                                history.append(team)
                            votes = Counter(history)
                            if not overhead and (box[3] - box[1]) >= h * .42:
                                recent = recent_close_kit.setdefault(track_id, deque(maxlen=12))
                                recent.append((processed, team))
                                limit = fps / stride * .4
                                visible_teams = [
                                    label for index, label in recent if processed - index <= limit and label is not None
                                ]
                                if team is None and len(visible_teams) >= 2 and len(set(visible_teams)) == 1:
                                    team = visible_teams[-1]
                            if votes and votes.most_common(1)[0][1] >= 3:
                                team = votes.most_common(1)[0][0]
                            # Tracks can swap people when two players cross: three fresh reads of the
                            # other kit in a row beat the older majority.
                            if read and len(history) >= 3 and list(history)[-3:] == [read] * 3:
                                team = read
                        if not overhead and label not in ("goalkeeper", "goalkeepers"):
                            hit = any(box_iou(box, ref) >= .45 for ref in referee_boxes)
                            # Goalkeepers also wear a third kit, so colour alone decides only when no
                            # detector has a referee class.
                            if not hit and not referee_ids and referee_model is None and other_kit is not None and team is None:
                                kit = _kit_rgb(frame, box)
                                hit = kit is not None and float(np.linalg.norm(kit - other_kit)) < 45 and min(
                                    float(np.linalg.norm(kit - colors["A"])), float(np.linalg.norm(kit - colors["B"]))) > 80
                            checked = referee_checked or (not referee_ids and referee_model is None and other_kit is not None)
                            if referees.update(track_id, hit if checked or hit else None):
                                label, team = "referee", None
                        players.append({"track_id": track_id, "team": team, "class": label,
                                        "confidence": None if overhead else round(float(confidence), 4), "box": box,
                                        "source": "overhead_shadow" if overhead else player_model_id,
                                        "foot_x": (box[0]+box[2])/2, "foot_y": (box[1]+box[3])/2 if overhead else box[3]})
                if temporal and temporal_team_evidence:
                    for removed in tracker.removed_stracks[-50:]:
                        temporal_team_evidence.pop(removed.track_id + track_offset, None)
                numbers.update(frame, players, processed)
                if (not overhead and params.get("distant_ball_recovery") and ball_classes
                        and ball_memory.observed and processed - ball_memory.observed[-1][0] <= 3
                        and not any(item["confidence"] >= .25 for item in candidates)):
                    _, last_x, last_y = ball_memory.observed[-1]
                    radius = round(w * .15)
                    left, right = max(0, round(last_x) - radius), min(w, round(last_x) + radius)
                    top, bottom = max(0, round(last_y) - radius), min(h, round(last_y) + radius)
                    crop = frame[top:bottom, left:right]
                    result = model.predict(crop, imgsz=640, classes=ball_only, conf=.20,
                                           device=device, verbose=False)[0].boxes
                    for coords, confidence in zip(result.xyxy.tolist(), result.conf.tolist()):
                        x1, y1, x2, y2 = map(int, coords)
                        if not 0 < max(x2 - x1, y2 - y1) <= w * .013:
                            continue
                        candidates.append({"x": left + (x1 + x2) / 2, "y": top + (y1 + y2) / 2,
                                           "box": (left+x1, top+y1, left+x2, top+y2),
                                           "confidence": confidence, "source": "distant_ball_crop"})
                    candidates = merge_ball_candidates(candidates, max(12.0, w * .006))
                if filter_player_heads:
                    visible_candidates = [
                        candidate for candidate in candidates
                        if not looks_like_player_head(candidate, players, h)
                        and not looks_like_player_shirt(candidate, players)
                    ]
                else:
                    visible_candidates = candidates
                if track_offline:
                    top = grass_top(frame)
                    visible_candidates = [c for c in visible_candidates if not above_grass(c, top, w, h)]
                    track_candidates = [
                        {"x": round(c["x"], 1), "y": round(c["y"], 1), "confidence": round(float(c["confidence"]), 4),
                         "size": float(max(c["box"][2] - c["box"][0], c["box"][3] - c["box"][1])), "source": c.get("source")}
                        for c in visible_candidates]
                ball = ball_memory.update(processed, visible_candidates, w, h, model_id)
                if len(visible_candidates) != len(candidates):
                    ball["candidate_count"] = len(candidates)
                    if ball["status"] == "unknown":
                        ball.update(status="unreliable_candidate", source=model_id, rejection_reason="player_head_overlap")
                if overhead and aerial_ball is not None:
                    moving = aerial_ball.observe(frame, players, 1 - params.get("overhead_right_exclusion", 0),
                                                 sample_seconds)
                    if moving is not None:
                        ball = _motion_observation(moving, "overhead_motion", len(candidates))
                    else:
                        # An isolated detector hit can be a penalty spot or shirt detail.
                        ball = {"x": None, "y": None, "status": "unreliable_candidate" if candidates else "unknown",
                                "confidence": None, "source": model_id if candidates else None,
                                "candidate_count": len(candidates),
                                "rejection_reason": "no_independent_ball_motion" if candidates else None}
                elif not overhead:
                    following_release, pending_release = pending_release, None
                    if ball["status"] != "observed" and following_release is not None:
                        ball = _motion_observation(following_release, "close_release_motion", len(candidates))
                    elif ball["status"] != "observed" and release_anchor is not None and following is not None:
                        if following.shape[:2] != (h, w):
                            if following.shape[1] > params["max_width"]:
                                following = cv2.resize(following, (w, h))
                        if (following.shape == frame.shape and
                                not is_hard_cut(scene, scene_signature(following))):
                            recovered = confirm_close_release(frame, following, release_anchor, sample_seconds)
                            if recovered:
                                here, pending_release = recovered
                                ball = _motion_observation(here, "close_release_motion", len(candidates))
                                ball_memory.observed.clear()
                                ball_memory.provisional = None
                    release_anchor = None
                if ball["source"] == "close_release_motion":
                    # A ball moving freely after contact is not player control.
                    possession = PossessionState(params["possession_distance_fraction"],
                                                 params["confirmation_frames"], params["missing_ball_grace_frames"], temporal=temporal)
                    state, reason = "unknown", "ball_in_release"
                else:
                    state, reason = possession.update(ball, players, w, h, params["ball_association_confidence"])
                    if ball["source"] == "overhead_motion":
                        reason = "motion_without_confirmed_control"
                if state in ("A", "B") and reason in CONTROL_REASONS and ball["status"] == "observed":
                    controller = possession.controller
                if (not overhead and state in ("A", "B") and ball["status"] == "observed"
                        and (ball["confidence"] or 0) >= .45 and ball.get("box")):
                    left, top, right, bottom = ball["box"]
                    bw, bh = right - left, bottom - top
                    if bw >= .035 * w and bh >= .042 * h:
                        release_anchor = Blob(ball["x"], ball["y"], bw * bh, bw, bh)
            if cut:
                reason = "camera_cut"
            box = ball.get("box")
            ball["size"] = float(max(box[2] - box[0], box[3] - box[1])) if box and ball["status"] == "observed" else None
            draw_overlay(frame, players, ball, controller, draw_colors,
                         f"Possession: {state} | Ball: {(overlay_ball_label(ball, w) or ball['status']).replace('Ball · ', '').replace('Ball', 'observed').replace('_', ' ')}"
                         if play_state == "live" else "Non-play view")
            if writer is None:
                segment_raw = segment_dir / f"segment_{segment_index:05d}.raw.mp4"
                writer = cv2.VideoWriter(str(segment_raw), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))
                if not writer.isOpened():
                    raise RuntimeError("Could not create annotated video")
            writer.write(frame)
            segment_count += 1
            batch.append({"frame_number": source_frame, "time_seconds": round(source_frame/fps, 3),
                          "ball_status": ball["status"], "ball_x": ball["x"], "ball_y": ball["y"],
                          "ball_confidence": ball["confidence"], "ball_source": ball["source"],
                          "ball_candidate_count": ball["candidate_count"],
                          "ball_rejection_reason": ball["rejection_reason"], "possession": state,
                          "possession_reason": reason, "ball_size": ball["size"],
                          "controller_track": controller, "play_state": play_state,
                          "ball_candidates": track_candidates,
                          "players": [{key: value for key, value in p.items() if key not in ("foot_x", "foot_y")}
                                      for p in players]})
            processed += 1
            if segment_count >= SEGMENT_SAMPLES:
                close_segment(source_frame + stride)
            elif len(batch) >= 20:
                progress(batch, processed, total, None)
                batch = []
        close_segment(end_frame)
        if batch:
            progress(batch, processed, total, None)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if processed == 0:
        raise ValueError("No frames were processed")
    chosen: dict[str, Path] = {}
    for path in sorted(segment_dir.glob("segment_*.mp4")):
        # Prefer the H.264 segment; keep the raw one only when encoding failed.
        if path.name[8:13] not in chosen or ".raw." in chosen[path.name[8:13]].name:
            chosen[path.name[8:13]] = path
    segments = [chosen[key] for key in sorted(chosen)]
    final_path = concat_segments(segments, final_path)
    return {"processed_frames": processed, "annotated_path": str(final_path), "frame_size": frame_size,
            "kit_colors": {"A": team_colors[0], "B": team_colors[1], "learned": kits is not None,
                           "samples": kits["samples"] if kits else 0},
            "model": model_id, "player_model": player_model_id, "start_seconds": start, "end_seconds": end,
            "non_play_frames_this_session": non_play_frames,
            "number_reader": {"enabled": numbers.enabled, "crops_read": numbers.attempts, "digit_reads": numbers.reads},
            "limitations": ["Team colors are estimates until reviewed", "Predicted ball positions are distinct from observed detections",
                            "Possession has no validated ground truth",
                            "Shirt numbers appear only after several agreeing reads of the same track"]
                            + (["Overhead player positions are shadow-supported proposals for sunlit grass footage"] if overhead else [])}
