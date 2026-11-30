"""Flag video moments with evidence of a forceful release from a tracked player."""
from __future__ import annotations

import math


def _near_player(frame: dict) -> dict | None:
    x, y = frame["ball_x"], frame["ball_y"]
    options = []
    for player in frame["players"]:
        left, top, right, bottom = player["box"]
        height = bottom - top
        if height < 20 or player["team"] not in ("A", "B"):
            continue
        # Box center is a poor estimate of foot position in a wide stride.
        dx = max(0, left - x, x - right)
        relative_distance = math.hypot(dx, bottom - y) / height
        if relative_distance <= .32:
            options.append((relative_distance, player))
    return min(options, key=lambda item: item[0])[1] if options else None


def shot_candidates(frames: list[dict], analysis_width: int) -> list[dict]:
    """Use observed ball positions only. A driven pass can also meet these rules."""
    observations = []
    candidates = []
    scene = 0
    for frame in frames:
        if frame.get("original_possession_reason", frame["possession_reason"]) == "camera_cut":
            observations.clear()
            scene += 1
        close_release = frame.get("ball_source") == "close_release_motion"
        if frame["ball_status"] != "observed" or ((frame["ball_confidence"] or 0) < .25 and not close_release):
            continue
        current_owner = None if close_release else _near_player(frame)
        now = frame["time_seconds"]
        observations = [item for item in observations if now - item[0]["time_seconds"] <= .48]
        if observations:
            release, player = observations[-1]
            if player is not None:
                before = [item for item in observations[:-1]
                          if item[1] is not None and item[1]["track_id"] == player["track_id"]
                          and release["time_seconds"] - item[0]["time_seconds"] >= .05]
                left, top, right, bottom = player["box"]
                height = bottom - top
                dx = frame["ball_x"] - release["ball_x"]
                dy = frame["ball_y"] - release["ball_y"]
                travel = math.hypot(dx, dy)
                elapsed = now - release["time_seconds"]
                outside = math.hypot(max(0, left - frame["ball_x"], frame["ball_x"] - right),
                                     abs(frame["ball_y"] - bottom))
                same_owner = current_owner is not None and current_owner["track_id"] == player["track_id"]
                if before and not same_owner and .05 <= elapsed <= .38:
                    anchor = before[-1][0]
                    previous_speed = math.hypot(release["ball_x"] - anchor["ball_x"],
                                                release["ball_y"] - anchor["ball_y"]) / (release["time_seconds"] - anchor["time_seconds"])
                    speed = travel / elapsed
                    standard_departure = travel >= max(analysis_width * .032, height * .36) and outside >= height * .4
                    motion_departure = close_release and elapsed <= .12 and travel >= analysis_width * .062
                    if ((standard_departure or motion_departure)
                            and speed >= max(analysis_width * .18, previous_speed * 1.7)):
                        candidates.append((scene, {
                            "start": release["time_seconds"], "end": now, "team": player["team"],
                            "track_id": player["track_id"], "displacement_px": round(travel, 1),
                            "speed_px_s": round(speed, 1), "status": "needs_review",
                            "evidence": "close_release_motion" if close_release else "detector_release",
                        }))
        observations.append((frame, current_owner))

    # A single action should generate one cue even if the ball is seen several times.
    merged = []
    for scene, candidate in candidates:
        if merged and scene == merged[-1][0] and candidate["start"] - merged[-1][1]["end"] < .8:
            if candidate["speed_px_s"] > merged[-1][1]["speed_px_s"]:
                merged[-1] = (scene, candidate)
        else:
            merged.append((scene, candidate))
    return [candidate for _, candidate in merged]
