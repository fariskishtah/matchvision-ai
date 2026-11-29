"""Player proposals for near-vertical grass footage with visible cast shadows."""
from __future__ import annotations

import cv2
import numpy as np


def player_proposals(frame: np.ndarray, colors: dict[str, np.ndarray], inset: float) -> list[dict]:
    """Return small kit/body regions supported by an adjacent elongated shadow."""
    height, width = frame.shape[:2]
    working_width = min(width, 1280)
    scale = working_width / width
    image = cv2.resize(frame, (working_width, round(height * scale))) if scale < 1 else frame
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    rgb = image[:, :, ::-1].astype(np.int16)
    red, green, blue = (rgb[:, :, k] for k in range(3))
    # Mark paint and bright neutral kits as proposals, but reject them without shadow support.
    white = (value >= 175) & (saturation < 87)
    cool = (hue >= 89) & (hue <= 148) & (saturation >= 45) & (value >= 62) & (blue > green + 5)
    warm = (hue < 37) & (red > 155) & (red >= green - 2) & (red > blue + 48)
    mask = (white | cool | warm).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    shadow = ((value < 66) & (green >= blue - 6)).astype(np.uint8)
    # Box sums give local evidence in any of four directions, without assuming sun bearing.
    integral = cv2.integral(shadow)
    limit = round(working_width * (1 - inset))
    rows, cols = image.shape[:2]
    factor = working_width / 1280

    def shadow_area(x: int, y: int, dx: int, dy: int) -> int:
        near, far, half = [max(1, round(n * factor)) for n in (6, 29, 6)]
        if dx:
            x1, x2 = sorted((x + dx * near, x + dx * far))
            y1, y2 = y - half, y + half
        else:
            x1, x2 = x - half, x + half
            y1, y2 = sorted((y + dy * near, y + dy * far))
        x1, x2 = max(0, x1), min(cols, x2)
        y1, y2 = max(0, y1), min(rows, y2)
        if x2 <= x1 or y2 <= y1:
            return 0
        return int(integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1])

    proposals = []
    for stat, center in zip(stats[1:], centers[1:]):
        left, top, w, h, area = map(int, stat)
        x, y = map(round, center)
        if x >= limit or not 4 * factor**2 <= area <= 155 * factor**2 or max(w, h) > 19 * factor:
            continue
        support = max(shadow_area(x, y, dx, dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        if support < 47 * factor**2:
            continue
        color = np.median(rgb[top:top+h, left:left+w][mask[top:top+h, left:left+w] > 0], axis=0)
        distances = sorted((float(np.linalg.norm(color - kit)), key) for key, kit in colors.items())
        (closest, team), (second, _) = distances
        if closest > 105 or second - closest < 22:
            team = None
        half = max(3, round(6 * factor))
        box = [max(0, x-half), max(0, y-half), min(cols, x+half), min(rows, y+half)]
        proposals.append({"box": [round(coord / scale) for coord in box], "team": team,
                          "support": support, "area": area})
    # When kit fragments blend with grass, use the body end of a shadow. Infer
    # the common direction from proposals with a clear dark side, across the frame.
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    votes = {direction: 0 for direction in directions}
    for item in proposals:
        bx, by, ex, ey = item["box"]
        x, y = round((bx + ex) * scale / 2), round((by + ey) * scale / 2)
        strengths = sorted((shadow_area(x, y, *direction), direction) for direction in directions)
        if strengths[-1][0] - strengths[-2][0] >= 24 * factor**2:
            votes[strengths[-1][1]] += 1
    best_direction = max(votes, key=votes.get)
    endpoints = []
    if votes[best_direction] >= 2 and votes[best_direction] > sum(votes.values()) / 2:
        _, labels, shadow_stats, _ = cv2.connectedComponentsWithStats(shadow, connectivity=8)
        dx, dy = best_direction
        for label, (left, top, w, h, area) in enumerate(shadow_stats[1:], 1):
            span, cross = (w, h) if dx else (h, w)
            if not (19 * factor <= span <= 140 * factor and span >= 2.5 * cross
                    and area >= 60 * factor**2):
                continue
            chunk = labels[top:top+h, left:left+w] == label
            ys, xs = np.nonzero(chunk)
            along = dx * xs + dy * ys
            edge = along <= along.min() + max(1, round(7 * factor))
            x = round(left + np.median(xs[edge]) - dx * 6 * factor)
            y = round(top + np.median(ys[edge]) - dy * 6 * factor)
            endpoints.append((x, y))
            if not (0 <= x < limit and 0 <= y < rows):
                continue
            half = max(3, round(6 * factor))
            box = [max(0, x-half), max(0, y-half), min(cols, x+half), min(rows, y+half)]
            proposals.append({"box": [round(coord / scale) for coord in box], "team": None,
                              "support": 0, "area": int(area)})

    if not endpoints:
        return []
    proposals = [item for item in proposals if any(
        abs((item["box"][0] + item["box"][2]) * scale / 2 - x) <= (23 if dx else 9) * factor
        and abs((item["box"][1] + item["box"][3]) * scale / 2 - y) <= (9 if dx else 23) * factor
        for x, y in endpoints)]
    selected = []
    for item in sorted(proposals, key=lambda p: (p["support"], p["area"]), reverse=True):
        x, y = item["box"][:2]
        radius = (8 if item["support"] else 14) * factor / scale
        if not any((x - p["box"][0]) ** 2 + (y - p["box"][1]) ** 2 < radius**2 for p in selected):
            selected.append(item)
    return selected
