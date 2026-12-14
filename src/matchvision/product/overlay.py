"""Burned-in evidence overlay shared by analysis and reviewed-video rendering."""
from __future__ import annotations

import cv2
import numpy as np

from .ball_recovery import MOTION_SOURCES

BALL_COLOR = (255, 0, 255)       # magenta: rare on pitches and kits
PREDICTED_COLOR = (255, 255, 0)  # cyan for short-gap estimates
ON_BALL_COLOR = (0, 230, 255)    # amber
UNKNOWN_TEAM = (175, 175, 175)
INK = (12, 18, 20)
DISTANT_FRACTION = .009
DISTANT_CONFIDENCE = .3


def hex_bgr(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def team_colors(color_a: str, color_b: str) -> dict[str | None, tuple[int, int, int]]:
    return {"A": hex_bgr(color_a), "B": hex_bgr(color_b), None: UNKNOWN_TEAM}


REFEREE_COLOR = (40, 40, 40)


def player_label(player: dict) -> str | None:
    """Team letter (and shirt number once read). Referees and unsorted players get no label."""
    team = player.get("team")
    if player.get("class") == "referee" or team not in ("A", "B"):
        return None
    number = player.get("number")
    return f"{team} · {number}" if number else team


def ball_label(ball: dict, width: int) -> str | None:
    """Words for the ball marker. None means no marker is drawn."""
    if ball.get("x") is None or ball.get("status") not in ("observed", "predicted", "estimated"):
        return None
    if ball["status"] in ("predicted", "estimated"):
        return "Ball · estimated"
    if ball.get("source") in MOTION_SOURCES:
        return "Ball · motion"
    size = ball.get("size") or 0
    confidence = ball.get("confidence")
    if (size and size < width * DISTANT_FRACTION) or (confidence is not None and confidence < DISTANT_CONFIDENCE):
        return "Ball · distant"
    return "Ball"


def _scale(width: int) -> float:
    # About 17 px text on a 1080p display.
    return max(.42, width / 1920 * .62)


def dashed_rectangle(image: np.ndarray, start: tuple[int, int], end: tuple[int, int],
                     color: tuple[int, int, int], thickness: int, dash: int = 7) -> None:
    (x1, y1), (x2, y2) = start, end
    for a, b, fixed, horizontal in ((x1, x2, y1, True), (x1, x2, y2, True), (y1, y2, x1, False), (y1, y2, x2, False)):
        for position in range(a, b, dash * 2):
            stop = min(position + dash, b)
            p, q = ((position, fixed), (stop, fixed)) if horizontal else ((fixed, position), (fixed, stop))
            cv2.line(image, p, q, color, thickness, cv2.LINE_AA)


def text_pill(image: np.ndarray, text: str, center_x: float, bottom: float,
              background: tuple[int, int, int], foreground: tuple[int, int, int], scale: float,
              bold: bool = False) -> int:
    """Draw a readable label above a point and return its top edge."""
    height, width = image.shape[:2]
    thickness = 2 if bold else 1
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    pad = max(3, int(text_height * .35))
    left = int(min(max(0, center_x - text_width / 2 - pad), width - text_width - 2 * pad))
    bottom = int(min(max(text_height + 2 * pad, bottom), height))
    top = bottom - text_height - baseline - 2 * pad
    cv2.rectangle(image, (left, top), (left + text_width + 2 * pad, bottom), background, -1)
    cv2.rectangle(image, (left, top), (left + text_width + 2 * pad, bottom), INK, 1)
    cv2.putText(image, text, (left + pad, bottom - baseline - pad + 1), cv2.FONT_HERSHEY_SIMPLEX,
                scale, foreground, thickness, cv2.LINE_AA)
    return top


def _contrast_text(color: tuple[int, int, int]) -> tuple[int, int, int]:
    b, g, r = color
    return INK if (.299 * r + .587 * g + .114 * b) > 140 else (250, 250, 250)


def draw_banner(image: np.ndarray, text: str) -> None:
    width = image.shape[1]
    scale = _scale(width) * 1.1
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    # A fixed minimum width lets a reviewed banner fully cover the original one.
    box_width = min(width, max(text_width + 28, int(width * .42)))
    cv2.rectangle(image, (0, 0), (box_width, text_height + baseline + 22), (36, 26, 11), -1)
    cv2.putText(image, text, (14, text_height + 11), cv2.FONT_HERSHEY_SIMPLEX, scale, (250, 250, 245), 2, cv2.LINE_AA)


def draw_overlay(image: np.ndarray, players: list[dict], ball: dict, controller: int | None,
                 colors: dict[str | None, tuple[int, int, int]], banner: str) -> None:
    height, width = image.shape[:2]
    scale = _scale(width)
    line = max(2, round(width / 900))
    on_ball_player, on_ball_top = None, None
    for player in players:
        x1, y1, x2, y2 = player["box"]
        referee = player.get("class") == "referee"
        color = REFEREE_COLOR if referee else colors.get(player.get("team"), UNKNOWN_TEAM)
        on_ball = controller is not None and player["track_id"] == controller
        cv2.rectangle(image, (x1, y1), (x2, y2), INK, line + 2, cv2.LINE_AA)
        cv2.rectangle(image, (x1, y1), (x2, y2), ON_BALL_COLOR if on_ball else color, line + (1 if on_ball else 0), cv2.LINE_AA)
        label = player_label(player)
        top = text_pill(image, label, (x1 + x2) / 2, y1 - 3, color, _contrast_text(color), scale * .82) if label else y1
        if on_ball:
            on_ball_player, on_ball_top = player, top
    label = ball_label(ball, width)
    if label:
        x, y = float(ball["x"]), float(ball["y"])
        half = max((ball.get("size") or 0) * .8, width * .011, 7)
        start, end = (round(x - half), round(y - half)), (round(x + half), round(y + half))
        if ball["status"] in ("predicted", "estimated"):
            dashed_rectangle(image, start, end, INK, line + 2)
            dashed_rectangle(image, start, end, PREDICTED_COLOR, line)
            color = PREDICTED_COLOR
        else:
            cv2.rectangle(image, start, end, INK, line + 2, cv2.LINE_AA)
            cv2.rectangle(image, start, end, BALL_COLOR, line, cv2.LINE_AA)
            color = BALL_COLOR
        ball_top = text_pill(image, label, x, start[1] - 4, color, _contrast_text(color), scale * .8, bold=True)
        if on_ball_player is not None and abs(x - sum(on_ball_player["box"][0::2]) / 2) < width * .08:
            on_ball_top = min(on_ball_top, ball_top)
    if on_ball_player is not None:
        # Drawn last so the ball marker never hides who is on the ball.
        x1, _, x2, _ = on_ball_player["box"]
        text_pill(image, f"ON BALL · {player_label(on_ball_player) or 'player'}", (x1 + x2) / 2, on_ball_top - 2,
                  ON_BALL_COLOR, INK, scale, bold=True)
    draw_banner(image, banner)
