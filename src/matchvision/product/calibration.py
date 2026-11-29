"""Manual, frame-specific image-to-pitch geometry."""
import cv2
import numpy as np


def project(matrix: np.ndarray, point: tuple[float, float]) -> tuple[float, float] | None:
    x, y, z = matrix @ np.array([*point, 1.0])
    if abs(z) < 1e-9 or not np.isfinite([x, y, z]).all():
        return None
    return float(x / z), float(y / z)


def fit_pitch(image: list[list[float]], pitch: list[list[float]]) -> tuple[np.ndarray, float]:
    """Fit four landmarks and check the fifth independently in pitch meters."""
    pixels = np.asarray(image, dtype=np.float32)
    meters = np.asarray(pitch, dtype=np.float32)
    for points in (pixels, meters):
        if len(cv2.convexHull(points[:4])) != 4:
            raise ValueError("The first four landmarks must span a convex area")
        if len(np.unique(points, axis=0)) != 5:
            raise ValueError("Choose five distinct landmarks")
    transform = cv2.getPerspectiveTransform(pixels[:4], meters[:4])
    if not np.isfinite(transform).all() or abs(np.linalg.det(transform)) < 1e-12:
        raise ValueError("The landmarks do not define a usable perspective")
    denominators = pixels[:4] @ transform[2, :2] + transform[2, 2]
    if not (np.all(denominators > 1e-9) or np.all(denominators < -1e-9)):
        raise ValueError("Landmark correspondence crosses the perspective horizon")
    check = project(transform, tuple(image[4]))
    if check is None:
        raise ValueError("The check landmark cannot be projected")
    error_meters = float(np.linalg.norm(np.asarray(check) - meters[4]))
    if error_meters > 2:
        raise ValueError(f"The fifth landmark misses by {error_meters:.1f} m. Recheck the points (maximum 2 m).")
    return transform, error_meters
