"""Read-only projection of a short, continuous shot from a manual pitch anchor."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .calibration import fit_pitch, project

MAX_SAMPLES = 151
MAX_SECONDS = 6
MAX_SIDE = 960


def _view(image: np.ndarray, players: list[dict], size: tuple[int, int]):
    """Find field texture, excluding detected bodies, broadcast graphics and stands."""
    h, w = image.shape[:2]
    scale = min(1., MAX_SIDE / max(h, w))
    w, h = round(w * scale), round(h * scale)
    small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    grass = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), (24, 28, 28), (96, 255, 255))
    mask = cv2.blur(grass, (25, 25)) > 155
    mask[:round(h * .11)] = False
    mask[round(h * .95):] = False
    for player in players:
        l, t, r, b = np.rint(np.array(player["box"]) * ([w / size[0], h / size[1]] * 2)).astype(int)
        mask[max(0, t-5):b+6, max(0, l-5):r+6] = False
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), mask.astype(np.uint8) * 255


def _area(points):
    return cv2.contourArea(cv2.convexHull(points.astype(np.float32)))


class FieldMotion:
    """Follow the same original features. Never chain extrapolated homographies."""
    def __init__(self, gray, mask, region):
        self.gray = gray
        self.region = region
        self.size = np.array(gray.shape[::-1], dtype=np.float32)
        points = cv2.goodFeaturesToTrack(gray, 650, .0008, 6, mask=mask, blockSize=5)
        self.points = points.reshape(-1, 2) if points is not None else np.empty((0, 2), np.float32)
        self.anchor = self.points.copy()
        self.last = region.copy()

    def step(self, gray, mask):
        if len(self.points) < 12:
            return None
        opts = dict(winSize=(21, 21), maxLevel=3)
        moved, visible, error = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None, **opts)
        back, returned, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, moved, None, **opts)
        valid = (visible.ravel() != 0) & (returned.ravel() != 0) & (error.ravel() < 18)
        valid &= np.linalg.norm(self.points - back, axis=1) < 1.2
        valid &= ((moved >= 0) & (moved < self.size - 1)).all(axis=1)
        idx = np.flatnonzero(valid)
        x, y = np.rint(moved[idx]).astype(int).T
        idx = idx[mask[y, x] > 0]
        if len(idx) < 12 or len(idx) < .35 * len(self.points):
            return None
        a, b = self.anchor[idx], moved[idx]
        matrix, accepted = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
        if matrix is None or not np.isfinite(matrix).all():
            return None
        keep = accepted.ravel().astype(bool)
        if keep.sum() < 12 or keep.mean() < .65 or _area(a[keep] / self.size) < .045:
            return None
        # Require support close to the area being measured, not just the far touchline.
        region = self.region * self.size
        support = cv2.convexHull(a[keep])
        overlap, _ = cv2.intersectConvexConvex(support, cv2.convexHull(region))
        if overlap < .55 * _area(region):
            return None
        if np.any(region @ matrix[2, :2] + matrix[2, 2] <= 1e-6):
            return None
        now = cv2.perspectiveTransform(region[None], matrix)[0] / self.size
        if not .75 <= _area(now) / _area(self.last) <= 1.33 or np.max(np.abs(now-self.last)) > .18:
            return None
        residual = np.linalg.norm(cv2.perspectiveTransform(a[keep][None], matrix)[0] - b[keep], axis=1)
        self.gray, self.points, self.anchor, self.last = gray, b[keep], a[keep], now
        scale = np.diag([*self.size, 1.])
        return (np.linalg.inv(scale) @ matrix @ scale, int(keep.sum()), round(float(np.median(residual)), 2))


def _positions(players, size, image_to_anchor, hull, pitch_matrix, dimensions):
    projected = []
    for player in players:
        l, t, r, b = player["box"]
        y = (t + b) / 2 if player.get("source") == "overhead_shadow" else b
        uv = ((l + r) / (2 * size[0]), y / size[1])
        if not all(0 <= v <= 1 for v in uv):
            continue
        p = project(image_to_anchor, uv)
        if p is None or cv2.pointPolygonTest(hull, p, False) < 0:
            continue
        xy = project(pitch_matrix, p)
        if xy is None or not all(0 <= v <= limit for v, limit in zip(xy, dimensions)):
            continue
        projected.append({"track_id": player["track_id"], "team": player.get("team"),
                          "point": [round(v, 3) for v in xy]})
    return projected


def follow_pitch(path: Path, rows: list[dict], calibration: dict, size: tuple[int, int],
                 stride: int, seconds: float) -> dict:
    """Return only the trustworthy prefix. Never overwrite manual landmarks."""
    pts = calibration["landmarks"]
    image = [[p["image_x"], p["image_y"]] for p in pts]
    pitch = [[p["pitch_x"], p["pitch_y"]] for p in pts]
    matrix, error = fit_pitch(image, pitch)
    dimensions = (calibration["length"], calibration["width"])
    region = np.asarray(image[:4], np.float32)
    hull = cv2.convexHull(region)
    if _area(region) < .005:
        raise ValueError("Choose landmarks spanning a larger part of the image.")
    if not rows or rows[0]["play_state"] == "non_play":
        raise ValueError("Start on a sampled frame during live play.")
    cap = cv2.VideoCapture(str(path))
    result = []
    stop = "end_of_run"
    try:
        first = rows[0]["frame_number"]
        if first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError("Cannot seek to the selected frame.")
        previous = first
        tracker = None
        for row in rows:
            number = row["frame_number"]
            elapsed = row["time_seconds"] - rows[0]["time_seconds"]
            if elapsed > seconds + 1e-6:
                stop = "time_limit"
                break
            if len(result) >= MAX_SAMPLES:
                stop = "sample_limit"
                break
            if row["play_state"] == "non_play" or (result and row["possession_reason"] == "camera_cut"):
                stop = "scene_change"
                break
            if result and (number != previous + stride or not 0 < row["time_seconds"] - result[-1]["time_seconds"] <= .5):
                stop = "sample_gap"
                break
            if not all(cap.grab() for _ in range(number - previous - 1)):
                stop = "decode_error"
                break
            ok, frame = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - number - 1) > .5:
                stop = "decode_error"
                break
            players = json.loads(row["players_json"])
            gray, mask = _view(frame, players, size)
            if tracker is None:
                tracker = FieldMotion(gray, mask, region)
                motion, n, residual = np.eye(3), None, None
            else:
                tracked = tracker.step(gray, mask)
                if tracked is None:
                    stop = "weak_alignment"
                    break
                motion, n, residual = tracked
            projected = _positions(players, size, np.linalg.inv(motion), hull, matrix, dimensions)
            result.append({"frame_number": number, "time_seconds": row["time_seconds"], "players": projected,
                           "inliers": n, "median_residual_px": residual,
                           "outline": cv2.convexHull(tracker.last).reshape(-1, 2).tolist()})
            previous = number
            if elapsed >= seconds - 1e-6:
                stop = "time_limit"
                break
    finally:
        cap.release()
    if not result:
        raise ValueError("The source frame could not be decoded.")
    return {"frames": result, "stop_reason": stop, "calibration": calibration,
            "check_error_m": round(error, 3), "coordinate_space": "pitch_meters",
            "source": "manual_anchor_optical_flow", "alignment_width_px": int(tracker.size[0])}
