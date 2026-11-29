"""Motion-confirmed proposals for a small ball above visible turf."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .ball_recovery import Blob


def _aligned(previous: np.ndarray, current: np.ndarray, inverse_scale: float) -> np.ndarray | None:
    points = cv2.goodFeaturesToTrack(previous, 250, .012, 8)
    if points is None or len(points) < 12:
        return None
    ends, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if ends is None or status is None:
        return None
    good = status.ravel().astype(bool)
    if good.sum() < 12:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(
        points[good] * inverse_scale, ends[good] * inverse_scale, ransacReprojThreshold=2.3,
    )
    if matrix is None or inliers is None or inliers.mean() < .66:
        return None
    return matrix


class AerialBallEvidence:
    """Follow compact regions and require a coherent sequence of three observations."""

    def __init__(self) -> None:
        self.previous: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.paths: list[deque[Blob]] = []

    def observe(self, frame: np.ndarray, players: list[dict], limit: float, dt: float) -> Blob | None:
        height, width = frame.shape[:2]
        unit = width / 1280
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resize = min(.5, 640 / width)
        small = cv2.resize(gray, (round(width * resize), round(height * resize)), interpolation=cv2.INTER_AREA)
        size = 2 * max(3, round(4.5 * unit)) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        previous, self.previous = self.previous, (small, bright, gray)
        if previous is None or not .035 <= dt <= .16:
            self.paths = []
            return None
        matrix = _aligned(previous[0], small, 1 / resize)
        if matrix is None:
            self.paths = []
            return None
        prior = cv2.warpAffine(previous[1], matrix, (width, height))
        change = cv2.subtract(bright, cv2.dilate(prior, np.ones((3, 3), np.uint8)))
        motion = cv2.absdiff(gray, cv2.warpAffine(previous[2], matrix, (width, height))) > 13
        sat = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]
        binary = (bright > 28) & (change > 17) & (gray > 105) & (sat < 100)
        margin = max(8, round(9 * unit))
        binary[:margin] = binary[-margin:] = False
        binary[:, :margin] = binary[:, min(width - margin, round(width * limit)):] = False
        _, _, stats, centers = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
        blobs = []
        near = max(6, round(12 * unit))
        context = max(12, round(22 * unit))
        radius = max(5, round(9 * unit))
        for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:]):
            if not (2.5 * unit**2 <= area <= 57 * unit**2 and max(w, h) <= 11 * unit
                    and max(w, h) <= 2.3 * min(w, h)):
                continue
            if any(abs((p["box"][0] + p["box"][2]) / 2 - x) <= near
                   and abs((p["box"][1] + p["box"][3]) / 2 - y) <= near for p in players):
                continue
            cx, cy = round(x), round(y)
            crop = frame[max(0,cy-near):cy+near, max(0,cx-near):cx+near].astype(np.int16)
            blue, green, red = crop.transpose(2, 0, 1)
            turf = (green > red + 3) & (green > blue + 5) & (green > 22)
            if float(turf.mean()) < .88:
                continue
            y1, y2 = max(0, cy-context), min(height, cy+context)
            x1, x2 = max(0, cx-context), min(width, cx+context)
            yy, xx = np.ogrid[y1:y2, x1:x2]
            surrounding = (yy - cy) ** 2 + (xx - cx) ** 2 > radius**2
            if float(motion[y1:y2, x1:x2][surrounding].mean()) > .058:
                continue
            context_colors = frame[y1:y2, x1:x2][surrounding].astype(np.int16)
            background = np.median(context_colors, axis=0)
            away_from_grass = np.max(np.abs(context_colors - background), axis=1) > 30
            if float(away_from_grass.mean()) > .025:
                continue
            blobs.append(Blob(float(x), float(y), int(area), int(w), int(h)))

        # First transform all prior points from their stabilized coordinates to this frame.
        histories = [[_mapped(matrix, item) for item in raw] for raw in self.paths]
        paths = []
        for blob in blobs[:180]:
            best = None
            best_error = float("inf")
            for old in histories:
                last = old[-1]
                movement = blob.point - last.point
                displacement = np.linalg.norm(movement)
                if not width * dt * .035 <= displacement <= width * dt * .7:
                    continue
                if not .36 <= blob.area / last.area <= 2.7:
                    continue
                error = float(displacement)
                if len(old) > 1:
                    velocity = old[-1].point - old[-2].point
                    error = float(np.linalg.norm(movement - velocity))
                    if error > max(unit * 2.7, np.linalg.norm(velocity) * .38):
                        continue
                if best is None or len(old) > len(best) or (len(old) == len(best) and error < best_error):
                    best, best_error = old, error
            paths.append(deque([*(best or []), blob], maxlen=7))
        self.paths = paths
        confirmed = [track for track in paths if len(track) >= 3]
        if len(confirmed) != 1:
            return None
        return confirmed[0][-1]


def _mapped(matrix: np.ndarray, point: Blob) -> Blob:
    x, y = matrix @ np.array([point.x, point.y, 1])
    return Blob(float(x), float(y), point.area, point.width, point.height)
