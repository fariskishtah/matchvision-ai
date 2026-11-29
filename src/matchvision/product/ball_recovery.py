"""Image evidence for a fast close-range release and tiny moving overhead balls."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


MOTION_SOURCES = frozenset({"overhead_motion", "close_release_motion"})


def ball_overlay_label(status: str, source: str | None) -> str:
    return "observed (motion)" if status == "observed" and source in MOTION_SOURCES else status


@dataclass(frozen=True)
class Blob:
    x: float
    y: float
    area: int
    width: int
    height: int

    @property
    def point(self) -> np.ndarray:
        return np.array([self.x, self.y])


def _release_blobs(frame: np.ndarray, anchor: Blob, seconds_ahead: float) -> list[Blob]:
    """Find compact light regions which can contain a motion-blurred ball."""
    height, width = frame.shape[:2]
    span_x = width * min(.39, seconds_ahead * 2.55)
    span_y = height * min(.36, seconds_ahead * 1.85)
    left, right = max(0, int(anchor.x - span_x)), min(width, int(anchor.x + span_x))
    top, bottom = max(0, int(anchor.y - span_y)), min(height, int(anchor.y + height * .075))
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), max(4, anchor.height * .29))
    saturation = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1]
    mask = ((cv2.subtract(gray, smooth) > 12) & (gray > 85) & (saturation < 115)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = []
    for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if x == 0 or y == 0 or x + w == crop.shape[1] or y + h == crop.shape[0]:
            continue
        if not (.09 * anchor.area <= area <= .85 * anchor.area
                and .25 * anchor.height <= h <= 1.1 * anchor.height and .95 * h <= w <= 4 * h
                and area >= .35 * w * h):
            continue
        blobs.append(Blob(cx + left, cy + top, int(area), int(w), int(h)))
    return blobs


def confirm_close_release(frame: np.ndarray, following: np.ndarray,
                          anchor: Blob, sample_seconds: float) -> tuple[Blob, Blob] | None:
    """Require two real image regions after a large departure from a large detected ball."""
    if not .035 <= sample_seconds <= .11 or frame.shape != following.shape:
        return None
    height, width = frame.shape[:2]
    if anchor.width < .035 * width or anchor.height < .042 * height:
        return None
    first = _release_blobs(frame, anchor, sample_seconds)
    second = _release_blobs(following, anchor, sample_seconds * 2)
    paths = []
    for current in first:
        step = current.point - anchor.point
        speed = float(np.linalg.norm(step))
        if speed < width * sample_seconds * .88 or abs(step[0]) < width * .035 or step[1] > -height * .022:
            continue
        for next_ball in second:
            movement = next_ball.point - current.point
            next_speed = float(np.linalg.norm(movement))
            if not .45 * speed <= next_speed <= 1.22 * speed:
                continue
            alignment = float(step @ movement) / (speed * next_speed)
            if (alignment < .87 or next_ball.area > current.area * .82
                    or next_ball.area < current.area * .23 or next_ball.y > current.y + .02 * height):
                continue
            shrink = next_ball.area / current.area
            error = (1 - alignment) * 3 + abs(next_speed / speed - .85) * .45 + abs(shrink - .56) * .6
            paths.append((error, current, next_ball))
    if not paths:
        return None
    paths.sort(key=lambda path: path[0])
    score, best, next_best = paths[0]
    ambiguous = any(other - score < .15 and math.hypot(candidate.x - best.x, candidate.y - best.y) > anchor.width * .55
                    for other, candidate, _ in paths[1:])
    return None if ambiguous else (best, next_best)
