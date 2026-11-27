"""Jersey color baseline. Calibrate once per video; ambiguous crops remain unknown."""
import cv2
import numpy as np


def jersey_hsv(frame: np.ndarray, box: tuple[int, int, int, int], min_saturation: int) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 - x1 < 5 or y2 - y1 < 8:
        return None
    crop = frame[y1 + (y2-y1)//8:y1 + (y2-y1)//2, x1 + (x2-x1)//4:x2 - (x2-x1)//4]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    pixels = hsv[hsv[:, 1] >= min_saturation]
    if len(pixels) < 10:
        return None
    return np.median(pixels.astype(float), axis=0)


def classify_jersey(color: np.ndarray | None, prototypes: dict[str, np.ndarray], min_distance_gap: float) -> str | None:
    if color is None or set(prototypes) != {"A", "B"}:
        return None
    # Hue wraps around at 180 in OpenCV; saturation and value also matter.
    distances = {}
    for team, proto in prototypes.items():
        hue = min(abs(color[0]-proto[0]), 180-abs(color[0]-proto[0]))
        distances[team] = float(np.linalg.norm([2*hue, color[1]-proto[1], (color[2]-proto[2])/2]))
    ordered = sorted(distances, key=distances.get)
    return ordered[0] if distances[ordered[1]] - distances[ordered[0]] >= min_distance_gap else None

