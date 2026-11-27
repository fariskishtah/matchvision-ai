"""Transparent possession state machine. Unknown time is counted explicitly."""
from dataclasses import dataclass
from math import hypot


@dataclass(frozen=True)
class Player:
    track_id: int
    team: str | None
    foot_x: float
    foot_y: float


@dataclass(frozen=True)
class Ball:
    x: float
    y: float


class PossessionEstimator:
    def __init__(self, distance_fraction: float, confirmation_frames: int, grace_frames: int):
        if not 0 < distance_fraction < 1 or confirmation_frames < 1 or grace_frames < 0:
            raise ValueError("Invalid possession settings")
        self.distance_fraction = distance_fraction
        self.confirmation_frames = confirmation_frames
        self.grace_frames = grace_frames
        self.current: str | None = None
        self.candidate: str | None = None
        self.candidate_count = 0
        self.missing_count = 0
        self.counts: dict[str, int] = {"A": 0, "B": 0, "unknown": 0}

    def update(self, ball: Ball | None, players: list[Player], width: int, height: int) -> dict:
        if width <= 0 or height <= 0:
            raise ValueError("Frame dimensions must be positive")
        nearest = None
        distance = None
        reason = "ball_missing" if ball is None else "no_eligible_player"
        if ball is not None:
            eligible = [p for p in players if p.team in ("A", "B")]
            if eligible:
                nearest = min(eligible, key=lambda p: hypot(p.foot_x-ball.x, p.foot_y-ball.y))
                distance = hypot(nearest.foot_x-ball.x, nearest.foot_y-ball.y)
                if distance > self.distance_fraction * hypot(width, height):
                    reason = "ball_too_far"
                    nearest = None
                else:
                    reason = "near_player"
        observed = nearest.team if nearest else None
        if ball is None and self.current is not None and self.missing_count < self.grace_frames:
            self.missing_count += 1
            reason = "short_ball_occlusion"
        else:
            self.missing_count = 0
            if observed is None:
                self.current = None
                self.candidate = None
                self.candidate_count = 0
            elif observed == self.current:
                self.candidate = None
                self.candidate_count = 0
            else:
                self.candidate_count = self.candidate_count + 1 if observed == self.candidate else 1
                self.candidate = observed
                if self.candidate_count >= self.confirmation_frames:
                    self.current = observed
                    self.candidate = None
                    self.candidate_count = 0
        team = self.current or "unknown"
        self.counts[team] += 1
        total = sum(self.counts.values())
        return {"team": team, "reason": reason, "nearest_track_id": nearest.track_id if nearest else None,
                "distance_pixels": round(distance, 2) if distance is not None else None,
                "share_all_frames": {k: v / total for k, v in self.counts.items()},
                "counts": dict(self.counts)}

