"""Time-weighted possession from the effective sampled-frame timeline."""
# Ball seen moving or lying with no player close enough to control it.
FREE_REASONS = frozenset({"no_nearby_verified_team", "ball_in_release", "motion_without_confirmed_control"})
TEAM_STATES = ("A", "B")
TIMELINE_STATES = ("A", "B", "contested", "free", "unknown", "non_play")
# A split needs this many seconds of confirmed team control.
MIN_CONTROL_SECONDS = 5.0


def timeline_state(frame: dict) -> str:
    """Model or reviewed state, with free-ball and non-play time kept separate."""
    if frame["possession_reason"] == "manual_review":
        return frame["possession"]
    if frame.get("play_state", "live") != "live":
        return "non_play"
    if frame["possession_reason"] in ("brief_ball_gap", "awaiting_confirmation", "pending_confirmation_through_gap"):
        return "unknown"
    if frame["possession"] == "unknown" and frame["possession_reason"] in FREE_REASONS:
        return "free"
    return frame["possession"]


def possession_intervals(frames: list[dict], end_seconds: float, sample_seconds: float,
                         *, start_seconds: float | None = None, reviews: list[dict] | None = None) -> list[dict]:
    """With explicit reviews, use original samples and split exactly at review boundaries.

    Reviews are chronological. The last matching half-open range wins, even between samples.
    """
    intervals = []
    boundaries = sorted({r[k] for r in reviews or [] for k in ("start", "end")})

    def append(start: float, end: float, state: str, reviewed: bool, samples: int,
               *, cut: bool = False, missing: bool = False) -> None:
        if end <= start:
            return
        stops = [t for t in boundaries if start < t < end] + [end]
        for stop in stops:
            override = next((r for r in reversed(reviews or []) if r["start"] <= start < r["end"]), None)
            attrs = {"state": override["team"] if override else state, "reviewed": reviewed or bool(override),
                     "cut": cut, "missing": missing and not override}
            if intervals and all(intervals[-1][k] == v for k, v in attrs.items()):
                interval = intervals[-1]
                interval["end"] = stop
                interval["duration"] = round(stop - interval["start"], 6)
                interval["frames"] += samples
            else:
                intervals.append({"start": start, "end": stop, "duration": round(stop - start, 6),
                                  **attrs, "frames": samples})
            start, samples, cut = stop, 0, False

    if frames and start_seconds is not None:
        append(start_seconds, min(frames[0]["time_seconds"], end_seconds), "unknown", False, 0)
    for index, frame in enumerate(frames):
        start = frame["time_seconds"]
        next_start = min(end_seconds, frames[index + 1]["time_seconds"]) if index + 1 < len(frames) else end_seconds
        # Millisecond rounding can change a normal sampling interval slightly.
        supported_end = next_start if next_start - start <= sample_seconds * 1.5 else start + sample_seconds
        if reviews is not None and frame["possession_reason"] == "manual_review" and "original_possession" in frame:
            frame = {"possession": frame["original_possession"], "possession_reason": frame["original_possession_reason"],
                     "play_state": frame["original_play_state"]}
        reason = frame["possession_reason"]
        append(start, supported_end, timeline_state(frame), reason == "manual_review", 1,
               cut=reason == "camera_cut", missing=reason in ("brief_ball_gap", "ball_not_confidently_observed",
                                                             "pending_confirmation_through_gap"))
        append(supported_end, next_start, "unknown", False, 0)
    return intervals


# The product reports 50-50, 60-40, 70-30 or 80-20 (either way), and 50-50 without evidence.
SPLITS = (50, 60, 70, 80)
# Possession stays with the last team in control while the ball is passed, loose, contested or
# briefly unseen, until the other team takes it, play stops, or no touch is confirmed for this long.
CARRY_SECONDS = 12.0
# A lost ball provides much weaker evidence than a visible pass.
MISSING_BALL_SECONDS = 4.0
WINDOW_MIN_CONTROL_SECONDS = 3.0


def bucket_split(share_a: float | None) -> dict[str, int]:
    """Snap Team A's share to 50-50, 60-40, 70-30 or 80-20 (either way), always summing to 100."""
    if share_a is None:
        return {"A": 50, "B": 50}
    lead = round(abs(share_a - .5) * 100, 8)
    bucket = 50 if lead < 5 else 60 if lead < 15 else 70 if lead < 25 else 80
    a = bucket if share_a >= .5 else 100 - bucket
    return {"A": a, "B": 100 - a}


def _raw_percent(seconds: dict[str, float], control: float) -> dict[str, float]:
    a = round(seconds["A"] / control * 100, 1)
    return {"A": a, "B": round(100 - a, 1)}


def estimated_intervals(intervals: list[dict]) -> list[dict]:
    """Mark stretches without a team in control; they are never assigned to a team."""
    return [{**interval, "estimated_state": interval["state"],
             "fallback": interval["state"] not in (*TEAM_STATES, "non_play")} for interval in intervals]


def carried_intervals(intervals: list[dict], carry: float = CARRY_SECONDS) -> list[dict]:
    """Team possession over time: confirmed control, carried through passes and loose balls."""
    out: list[dict] = []
    team, last_control = None, 0.0
    clock = intervals[0]["start"] if intervals else 0.0

    def add(start: float, end: float, owner: str, confirmed: bool) -> None:
        if end <= start:
            return
        # Keep direct and estimated segments separate for exact window intersections.
        if (out and out[-1]["team"] == owner and bool(out[-1]["confirmed_seconds"]) == confirmed
                and abs(out[-1]["end"] - start) < 1e-6):
            out[-1]["end"] = end
            out[-1]["confirmed_seconds"] += (end - start) if confirmed else 0
        else:
            out.append({"start": start, "end": end, "team": owner, "confirmed_seconds": (end - start) if confirmed else 0})

    for interval in intervals:
        # Avoid cumulative rounding drift on long videos with fractional frame periods.
        start = clock
        end = interval["end"] if abs(interval["start"] - clock) < 1e-6 else clock + interval["duration"]
        state = interval["state"]
        clock = end
        if state in TEAM_STATES:
            team, last_control = state, end
            add(start, end, state, True)
        elif state == "non_play" or interval.get("cut") or interval["reviewed"]:
            team = None
        elif team is not None:
            limit = last_control + (min(carry, MISSING_BALL_SECONDS) if interval.get("missing") else carry)
            add(start, min(end, limit), team, False)
            if end >= limit:
                team = None
    for item in out:
        item["start"], item["end"] = round(item["start"], 6), round(item["end"], 6)
        item["confirmed_seconds"] = round(item["confirmed_seconds"], 6)
    return out


def possession_headline(intervals: list[dict]) -> dict:
    """Possession share of team time (carried through passes), snapped to 50-50 ... 80-20.
    Without at least MIN_CONTROL_SECONDS of confirmed control it is 50-50."""
    seconds = {state: 0.0 for state in TIMELINE_STATES}
    reviewed = reviewed_control = 0.0
    for interval in intervals:
        state, duration = interval["state"], interval["duration"]
        seconds[state] = seconds.get(state, 0.0) + duration
        if interval["reviewed"]:
            reviewed += duration
            if state in TEAM_STATES:
                reviewed_control += duration
    live = sum(value for state, value in seconds.items() if state != "non_play")
    control = seconds["A"] + seconds["B"]
    carried = {team: 0.0 for team in TEAM_STATES}
    for item in carried_intervals(intervals):
        carried[item["team"]] += item["end"] - item["start"]
    team_time = carried["A"] + carried["B"]
    enough = bool(live) and round(control, 6) >= MIN_CONTROL_SECONDS and team_time > 0
    split = bucket_split(carried["A"] / team_time if enough else None)
    return {
        "status": "ok",
        "evidence": "measured" if enough else "none",
        "percent": split,
        "estimated_percent": split,
        "measured_percent": _raw_percent(carried, team_time) if team_time else None,
        "confirmed_control_seconds": round(control, 3),
        "confirmed_percent": _raw_percent(seconds, control) if control else None,
        "reviewed_control_seconds": round(reviewed_control, 3),
        "carried_seconds": round(max(0.0, team_time - control), 3),
        "team_seconds": {team: round(value, 3) for team, value in carried.items()},
        "live_seconds": round(live, 3),
        "control_coverage": round(control / live, 4) if live else None,
        "possession_coverage": round(team_time / live, 4) if live else None,
        "seconds": {state: round(value, 3) for state, value in seconds.items()},
        "reviewed_seconds": round(reviewed, 3),
        "denominator": "Team time within live play (confirmed control carried through passes and loose balls), snapped to 50-50, 60-40, 70-30 or 80-20",
        "minimums": {"seconds": MIN_CONTROL_SECONDS, "carry_seconds": CARRY_SECONDS,
                     "missing_ball_seconds": MISSING_BALL_SECONDS, "window_seconds": WINDOW_MIN_CONTROL_SECONDS},
    }


def window_size(span: float) -> float:
    return 300.0 if span >= 2400 else 120.0 if span >= 600 else 60.0


def possession_windows(intervals: list[dict], start: float, end: float, size: float) -> list[dict]:
    """Possession per time window, so the split can be followed through the match."""
    carried = carried_intervals(intervals)
    windows = []
    edge = start
    while edge < end - 1e-6:
        stop = min(end, edge + size)
        team = {key: 0.0 for key in TEAM_STATES}
        confirmed = 0.0
        for item in carried:
            overlap = min(stop, item["end"]) - max(edge, item["start"])
            if overlap > 0:
                team[item["team"]] += overlap
                if item["confirmed_seconds"]:
                    confirmed += overlap
        total = team["A"] + team["B"]
        enough = round(confirmed, 6) >= WINDOW_MIN_CONTROL_SECONDS and total > 0
        windows.append({"start": round(edge, 3), "end": round(stop, 3),
                        "confirmed_control_seconds": round(confirmed, 3),
                        "percent": bucket_split(team["A"] / total) if enough else None,
                        "measured_percent": _raw_percent(team, total) if enough else None,
                        "team_seconds": {key: round(value, 3) for key, value in team.items()}})
        edge = stop
    return windows
