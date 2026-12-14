"""Give every live frame a ball position when the ball was seen on both sides of a short gap.

Raw detections stay in the database. Filled points are marked ``estimated`` so the app and
exports can draw and count them apart from what the detector actually saw."""
from __future__ import annotations

MAX_GAP_SECONDS = 2.0  # measured: 4 s doubled wrong-place balls on the 60-frame reference
HOLD_SECONDS = 0.0  # holding at stretch ends mostly drew balls that were not there


def _breaks(row: dict) -> bool:
    return row.get("play_state") == "non_play" or row.get("possession_reason") == "camera_cut"


def fill_ball_gaps(rows: list[dict], max_gap: float = MAX_GAP_SECONDS, hold: float = HOLD_SECONDS) -> list[dict]:
    """Interpolate between observed balls inside one live stretch; hold briefly at its ends."""
    stretch: list[dict] = []
    for row in rows + [None]:
        if row is None or _breaks(row):
            _fill_stretch(stretch, max_gap, hold)
            stretch = []
        else:
            stretch.append(row)
    return rows


def _fill_stretch(rows: list[dict], max_gap: float, hold: float) -> None:
    anchors = [i for i, row in enumerate(rows) if row.get("ball_status") == "observed" and row.get("ball_x") is not None]
    if not anchors:
        return
    for left, right in zip(anchors, anchors[1:]):
        a, b = rows[left], rows[right]
        span = b["time_seconds"] - a["time_seconds"]
        if right - left < 2 or span <= 0 or span > max_gap:
            continue
        for row in rows[left + 1:right]:
            t = (row["time_seconds"] - a["time_seconds"]) / span
            _set(row, a["ball_x"] + (b["ball_x"] - a["ball_x"]) * t, a["ball_y"] + (b["ball_y"] - a["ball_y"]) * t)
    first, last = rows[anchors[0]], rows[anchors[-1]]
    for row in rows[:anchors[0]]:
        if first["time_seconds"] - row["time_seconds"] <= hold:
            _set(row, first["ball_x"], first["ball_y"])
    for row in rows[anchors[-1] + 1:]:
        if row["time_seconds"] - last["time_seconds"] <= hold:
            _set(row, last["ball_x"], last["ball_y"])


def _set(row: dict, x: float, y: float) -> None:
    if row.get("ball_status") == "observed":
        return
    row.update(ball_x=round(x, 1), ball_y=round(y, 1), ball_status="estimated", ball_source="gap_fill")
