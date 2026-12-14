"""Flag video moments with evidence of a forceful release from a tracked player."""
from __future__ import annotations

from bisect import bisect_right
import math


def _camera_cut(frame: dict) -> bool:
    return frame.get("original_possession_reason", frame.get("possession_reason")) == "camera_cut"


def _near_player(frame: dict) -> dict | None:
    x, y = frame["ball_x"], frame["ball_y"]
    options = []
    for player in frame["players"]:
        left, top, right, bottom = player["box"]
        height = bottom - top
        if height < 20:
            continue
        # Box center is a poor estimate of foot position in a wide stride.
        dx = max(0, left - x, x - right)
        relative_distance = math.hypot(dx, bottom - y) / height
        if relative_distance <= .32:
            options.append((relative_distance, player))
    nearest = min(options, key=lambda item: item[0])[1] if options else None
    return nearest if nearest is not None and nearest["team"] in ("A", "B") else None


def shot_candidates(frames: list[dict], analysis_width: int, intervals: list[dict] | None = None) -> list[dict]:
    """Use observed ball positions only. A driven pass can also meet these rules."""
    observations = []
    candidates = []
    scene = 0
    for frame in frames:
        if _camera_cut(frame) or frame.get("play_state") == "non_play":
            observations.clear()
            scene += 1
        if frame.get("play_state") == "non_play":
            continue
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
                            "track_id": player["track_id"], "number": player.get("number"),
                            "release_frame": release.get("frame_number"), "displacement_px": round(travel, 1),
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
    if not merged:
        return []
    result = [candidate for _, candidate in merged]
    times = [frame["time_seconds"] for frame in frames]
    non_play_starts = [interval["start"] for interval in (intervals or []) if interval["state"] == "non_play"]
    for candidate in result:
        end = candidate["end"]
        start_index = bisect_right(times, end)
        stop_index = bisect_right(times, end + FOLLOW_SECONDS, lo=start_index)
        replay_index = bisect_right(non_play_starts, end)
        replay = non_play_starts[replay_index] if replay_index < len(non_play_starts) else None
        _classify(candidate, frames[start_index:stop_index], replay)
    return result


FOLLOW_SECONDS = 1.5
REPLAY_SECONDS = 15.0


def _classify(candidate: dict, frames: list[dict], replay: float | None) -> None:
    """Separate likely passes from possible shots using what happens next.

    Crosses and clearances need pitch geometry, so they stay possible shots
    for the reviewer unless a teammate is seen taking control.
    """
    evidence = []
    receiver = None
    for frame in frames:
        if _camera_cut(frame) or frame.get("play_state") == "non_play":
            break
        controller = frame.get("controller_track")
        if controller is not None and controller != candidate["track_id"] and frame["possession"] in ("A", "B"):
            receiver = (frame["possession"], controller, frame["time_seconds"])
            break
    if receiver and receiver[0] == candidate["team"]:
        evidence.append("teammate_took_control")
        candidate["classification"] = "likely_pass"
    else:
        if receiver:
            evidence.append("opponent_took_control")
        candidate["classification"] = "possible_shot"
    candidate["receiver"] = {"team": receiver[0], "track_id": receiver[1], "time": receiver[2]} if receiver else None
    candidate["replay_at"] = replay if replay is not None and replay <= candidate["end"] + REPLAY_SECONDS else None
    if candidate["replay_at"] is not None:
        evidence.append("non_play_view_follows")
    candidate["follow_up_evidence"] = evidence
