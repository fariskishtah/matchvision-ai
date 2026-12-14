"""Offline ball tracking over a whole live stretch.

The live loop keeps every plausible ball candidate per sample. Once a stretch is complete, this
module picks the ball with hindsight: the highest-scoring chain of candidates whose steps a ball
could travel, found again and again in the time left on either side of each accepted chain.
A chain needs several detections, so one shirt, head or advert does not become the ball, and a
weak detection is kept when the samples around it agree with it.
"""
from __future__ import annotations

import math

THETA = .08  # a candidate adds (confidence - THETA): weaker ones only help as part of a chain
SPEED = .5  # largest believable ball step, as a share of the frame diagonal per second
SLACK = 20.0  # pixels allowed on top of SPEED, for box jitter
LINK_COST = .05  # cost of using the full reach of a step (scaled by distance / reach)
SKIP_COST = .25  # cost per second of samples skipped inside a chain
MAX_SKIP_SECONDS = 1.0  # longest gap a chain may bridge
MIN_DETECTIONS = 3
FILL_SECONDS = 2.0  # gaps inside a chain up to this long are drawn as estimated positions
# Balls found from motion rather than a detector box are kept as the live loop found them.
MAX_BLOCK = 600  # samples per search block: keeps one long single-camera stretch from going quadratic
MAX_CANDIDATES = 8
MOTION_SOURCES = frozenset({"close_release_motion", "overhead_motion"})


def _breaks(row: dict) -> bool:
    return row.get("play_state") == "non_play" or row.get("possession_reason") == "camera_cut"


def stretches(rows: list[dict]) -> list[list[dict]]:
    out, current = [], []
    for row in rows:
        if _breaks(row):
            if current:
                out.append(current)
            current = [] if row.get("play_state") == "non_play" else [row]
        else:
            current.append(row)
    if current:
        out.append(current)
    return out


def best_chain(times: list[float], candidates: list[list[dict]], diag: float, lo: int, hi: int,
               theta: float = THETA, speed: float = SPEED, link_cost: float = LINK_COST,
               skip_cost: float = SKIP_COST, max_skip: float = MAX_SKIP_SECONDS) -> tuple[float, list[tuple[int, dict]]]:
    """Max-score chain of (sample index, candidate) using samples lo..hi-1."""
    best: dict[tuple[int, int], float] = {}
    prev: dict[tuple[int, int], tuple[int, int] | None] = {}
    count: dict[tuple[int, int], int] = {}
    top, top_key = 0.0, None
    for t in range(lo, hi):
        for i, c in enumerate(candidates[t]):
            gain = c["confidence"] - theta
            score, link, n = gain, None, 1
            s = t - 1
            while s >= lo and times[t] - times[s] <= max_skip:
                dt = times[t] - times[s]
                reach = speed * diag * dt + SLACK
                for j, d in enumerate(candidates[s]):
                    key = (s, j)
                    if key not in best:
                        continue
                    step = math.hypot(c["x"] - d["x"], c["y"] - d["y"])
                    if step > reach:
                        continue
                    gap = max(0.0, dt - (times[s + 1] - times[s] if s + 1 <= t else 0))
                    value = best[key] + gain - link_cost * step / reach - skip_cost * gap
                    if value > score:
                        score, link, n = value, key, count[key] + 1
                s -= 1
            best[(t, i)], prev[(t, i)], count[(t, i)] = score, link, n
            if score > top:
                top, top_key = score, (t, i)
    chain: list[tuple[int, dict]] = []
    key = top_key
    while key is not None:
        chain.append((key[0], candidates[key[0]][key[1]]))
        key = prev[key]
    chain.reverse()
    return top, chain


def _linkable(times: list[float], candidates: list[list[dict]], diag: float, speed: float, max_skip: float) -> list[list[dict]]:
    """Drop candidates no other candidate could reach within max_skip either way: they can never be in a chain."""
    def reachable(t: int, c: dict, direction: int) -> bool:
        s = t + direction
        while 0 <= s < len(times) and abs(times[s] - times[t]) <= max_skip:
            reach = speed * diag * abs(times[s] - times[t]) + SLACK
            if any(math.hypot(c["x"] - d["x"], c["y"] - d["y"]) <= reach for d in candidates[s]):
                return True
            s += direction
        return False
    return [[c for c in cands if reachable(t, c, -1) or reachable(t, c, 1)] for t, cands in enumerate(candidates)]


def chains(times: list[float], candidates: list[list[dict]], diag: float, min_detections: int = MIN_DETECTIONS,
           **params) -> list[list[tuple[int, dict]]]:
    """Non-overlapping chains: the best one, then recursively the best in the time left of it and right of it."""
    candidates = _linkable(times, [list(c) for c in candidates], diag, params.get("speed", SPEED),
                           params.get("max_skip", MAX_SKIP_SECONDS))
    found, todo = [], [(0, len(times))]
    while todo:
        lo, hi = todo.pop()
        if hi - lo < min_detections:
            continue
        score, chain = best_chain(times, candidates, diag, lo, hi, **params)
        if not chain or score <= 0:
            continue
        first, last = chain[0][0], chain[-1][0]
        if len(chain) < min_detections:
            # A strong but isolated box: drop it and look again, so weaker real chains around it survive.
            for t, c in chain:
                candidates[t] = [d for d in candidates[t] if d is not c]
            todo.append((lo, hi))
            continue
        found.append(chain)
        todo.append((lo, first))
        todo.append((last + 1, hi))
    return sorted(found, key=lambda ch: ch[0][0])


def track_stretch(rows: list[dict], width: int, height: int, fill_seconds: float = FILL_SECONDS, **params) -> None:
    """Set ball_x/ball_y/ball_status on rows of one live stretch from their ``ball_candidates``."""
    times = [row["time_seconds"] for row in rows]
    candidates = [sorted(row.get("ball_candidates") or [], key=lambda c: -c["confidence"])[:MAX_CANDIDATES] for row in rows]
    diag = math.hypot(width, height)
    for chain in chains(times, candidates, diag, **params):
        for (t, c), (u, d) in zip(chain, chain[1:]):
            _observe(rows[t], c)
            span = times[u] - times[t]
            if span <= fill_seconds:
                for k in range(t + 1, u):
                    f = (times[k] - times[t]) / span
                    _estimate(rows[k], c["x"] + (d["x"] - c["x"]) * f, c["y"] + (d["y"] - c["y"]) * f)
        _observe(rows[chain[-1][0]], chain[-1][1])


def _observe(row: dict, c: dict) -> None:
    if row.get("ball_source") in MOTION_SOURCES:
        return
    row.update(ball_x=round(c["x"], 1), ball_y=round(c["y"], 1), ball_status="observed",
               ball_confidence=round(c["confidence"], 4), ball_source=c.get("source", "ball_track"),
               ball_size=c.get("size"), ball_rejection_reason=None)


def _estimate(row: dict, x: float, y: float) -> None:
    if row.get("ball_status") == "observed" or row.get("ball_source") in MOTION_SOURCES:
        return
    row.update(ball_x=round(x, 1), ball_y=round(y, 1), ball_status="estimated", ball_source="ball_track_gap",
               ball_confidence=None, ball_size=None)


def track_ball(rows: list[dict], width: int, height: int, **params) -> list[dict]:
    """Replace the live loop's ball choice with the offline chains, stretch by stretch.
    Rows without stored candidates (older jobs) are left exactly as they are."""
    if not any("ball_candidates" in row for row in rows):
        return rows
    for stretch in stretches(rows):
        for row in stretch:
            if row.get("ball_status") in ("observed", "predicted", "estimated") and row.get("ball_source") not in MOTION_SOURCES:
                row.update(ball_x=None, ball_y=None, ball_status="unreliable_candidate" if row.get("ball_candidates") else "unknown",
                           ball_source=None, ball_confidence=None, ball_size=None)
        for start in range(0, len(stretch), MAX_BLOCK):
            track_stretch(stretch[start:start + MAX_BLOCK], width, height, **params)
    return rows


class PossessionReplay:
    """Possession again, sample by sample, from the stored players and the tracked ball, with the
    same state machine and the same resets (cuts, non-play views, free balls) as the live loop.
    Rows can be fed page by page."""

    def __init__(self, width: int, height: int, params: dict):
        self.width, self.height, self.params = width, height, params
        self.previous_live = False
        self.possession = self._fresh()

    def _fresh(self):
        from .analysis import PossessionState
        p = self.params
        return PossessionState(p["possession_distance_fraction"], p["confirmation_frames"],
                               p["missing_ball_grace_frames"], False, p.get("cv_evidence_mode") == "temporal")

    def step(self, row: dict) -> None:
        from .analysis import CONTROL_REASONS
        if row.get("play_state") == "non_play":
            self.previous_live = False
            return
        cut = row.get("possession_reason") == "camera_cut"
        if cut or not self.previous_live:
            self.possession = self._fresh()
        self.previous_live = True
        players = [{**p, "foot_x": (p["box"][0] + p["box"][2]) / 2, "foot_y": p["box"][3]}
                   for p in row.get("players") or [] if p.get("box")]
        ball = {"x": row.get("ball_x"), "y": row.get("ball_y"), "status": row.get("ball_status"),
                "confidence": row.get("ball_confidence")}
        controller = None
        if row.get("ball_source") == "close_release_motion":
            self.possession = self._fresh()
            state, reason = "unknown", "ball_in_release"
        else:
            state, reason = self.possession.update(ball, players, self.width, self.height,
                                                   self.params["ball_association_confidence"])
            if state in ("A", "B") and reason in CONTROL_REASONS and ball["status"] == "observed":
                controller = self.possession.controller
        row.update(possession=state, possession_reason="camera_cut" if cut else reason, controller_track=controller)


def recompute_possession(rows: list[dict], width: int, height: int, params: dict) -> None:
    replay = PossessionReplay(width, height, params)
    for row in rows:
        replay.step(row)
