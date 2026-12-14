"""Shirt-number evidence from repeated readable crops of the same tracked player.

Reading uses the macOS Vision text recognizer when it is installed. A number is
only confirmed after several agreeing reads of one track; conflicting reads revoke
it, so a tracker ID switch cannot silently carry a number to another player.
"""
from __future__ import annotations

from collections import Counter, deque
import re

import cv2
import numpy as np

TILE_HEIGHT = 112
MIN_BOX_FRACTION = .14
MIN_BOX_PIXELS = 96
MAX_CROPS_PER_FRAME = 8
ATTEMPT_EVERY = 3
RECHECK_EVERY = 15
CONFIRM_READS = 3
CONFIRM_SHARE = 1.0  # every read in the window must agree; stylised fonts misread consistently (14 -> 74)
REVOKE_READS = 1
_NUMBER = re.compile(r"\d{1,2}")


def reader_available() -> bool:
    try:
        import Vision  # noqa: F401
        return True
    except ImportError:
        return False


def torso_crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """Back and chest numbers sit in the upper-middle of the player box."""
    x1, y1, x2, y2 = box
    height, width = frame.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    top, bottom = max(0, y1 + int(bh * .1)), min(height, y1 + int(bh * .58))
    left, right = max(0, x1 + int(bw * .08)), min(width, x2 - int(bw * .08))
    if bottom - top < 24 or right - left < 16:
        return None
    return frame[top:bottom, left:right]


def readable(box: tuple[int, int, int, int], frame_height: int) -> bool:
    height = box[3] - box[1]
    return height >= max(MIN_BOX_PIXELS, frame_height * MIN_BOX_FRACTION)


def parse_number(text: str) -> int | None:
    cleaned = text.strip().replace(" ", "").replace("O", "0").replace("o", "0")
    if not _NUMBER.fullmatch(cleaned) or cleaned.startswith("0"):
        return None
    value = int(cleaned)
    return value if 1 <= value <= 99 else None


def _mosaic(crops: list[np.ndarray]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Stack crops vertically with wide gaps so each one is recognized as its own line."""
    pad = TILE_HEIGHT // 2
    tiles = []
    for crop in crops:
        scale = TILE_HEIGHT / crop.shape[0]
        tiles.append(cv2.resize(crop, (max(8, round(crop.shape[1] * scale)), TILE_HEIGHT), interpolation=cv2.INTER_CUBIC))
    width = max(tile.shape[1] for tile in tiles) + 2 * pad
    canvas = np.full((len(tiles) * (TILE_HEIGHT + pad) + pad, width, 3), 128, dtype=np.uint8)
    spans, y = [], pad
    for tile in tiles:
        canvas[y:y + TILE_HEIGHT, pad:pad + tile.shape[1]] = tile
        spans.append((y, y + TILE_HEIGHT))
        y += TILE_HEIGHT + pad
    return canvas, spans


def read_numbers(crops: list[np.ndarray]) -> list[tuple[int, float] | None]:
    """Return the best one- or two-digit read for each crop, or None."""
    if not crops:
        return []
    import objc
    import Vision
    from Foundation import NSData

    canvas, spans = _mosaic(crops)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        return [None] * len(crops)
    canvas_height = canvas.shape[0]
    best: list[tuple[int, float] | None] = [None] * len(crops)
    with objc.autorelease_pool():
        data = NSData.dataWithBytes_length_(encoded.tobytes(), len(encoded))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(False)
        success, _ = handler.performRequests_error_([request], None)
        if not success:
            return best
        for observation in request.results() or []:
            candidates = observation.topCandidates_(3)
            box = observation.boundingBox()
            # Vision boxes are normalized with the origin at the bottom left.
            center = (1 - (box.origin.y + box.size.height / 2)) * canvas_height
            index = next((i for i, (top, bottom) in enumerate(spans) if top <= center <= bottom), None)
            if index is None:
                continue
            for candidate in candidates:
                number = parse_number(str(candidate.string()))
                confidence = float(candidate.confidence())
                if number is not None and confidence >= .5:
                    if best[index] is None or confidence > best[index][1]:
                        best[index] = (number, confidence)
                    break
    return best


class NumberEvidence:
    """Temporal agreement for one track. Unknown is the default outcome."""

    def __init__(self):
        self.reads: deque[tuple[int, int, str | None]] = deque(maxlen=24)
        self.confirmed: int | None = None
        self.last_attempt = -10**9
        self.team: str | None = None

    def due(self, sample_index: int) -> bool:
        gap = RECHECK_EVERY if self.confirmed is not None else ATTEMPT_EVERY
        return sample_index - self.last_attempt >= gap

    def observe_team(self, team: str | None) -> None:
        if team is None:
            return
        if self.team is not None and team != self.team:
            self.revoke()
        self.team = team

    def revoke(self) -> None:
        self.confirmed = None
        self.reads.clear()

    def add(self, sample_index: int, number: int | None, team: str | None) -> int | None:
        self.last_attempt = sample_index
        self.observe_team(team)
        if number is None:
            return self.confirmed
        self.reads.append((sample_index, number, team))
        counts = Counter(value for _, value, _ in self.reads)
        if self.confirmed is not None:
            recent = Counter(value for _, value, _ in list(self.reads)[-6:] if value != self.confirmed)
            if recent and recent.most_common(1)[0][1] >= REVOKE_READS:
                # Any disagreeing recent read: a misread font, an ID switch or an occlusion merge.
                self.revoke()
            return self.confirmed
        top, count = counts.most_common(1)[0]
        frames = {index for index, value, _ in self.reads if value == top}
        if count >= CONFIRM_READS and len(frames) >= CONFIRM_READS and count / sum(counts.values()) >= CONFIRM_SHARE:
            self.confirmed = top
        return self.confirmed


class NumberReader:
    """Rate-limited per-frame reading for all visible tracks."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and reader_available()
        self.tracks: dict[int, NumberEvidence] = {}
        self.attempts = 0
        self.reads = 0

    def reset(self) -> None:
        self.tracks.clear()

    def forget(self, track_ids: set[int]) -> None:
        for track_id in track_ids:
            self.tracks.pop(track_id, None)

    def update(self, frame: np.ndarray, players: list[dict], sample_index: int) -> None:
        for player in players:
            evidence = self.tracks.setdefault(player["track_id"], NumberEvidence())
            evidence.observe_team(player.get("team"))
        if self.enabled:
            height = frame.shape[0]
            due = [player for player in players
                   if readable(player["box"], height) and self.tracks[player["track_id"]].due(sample_index)]
            due.sort(key=lambda player: player["box"][1] - player["box"][3])
            selected, crops = [], []
            for player in due[:MAX_CROPS_PER_FRAME]:
                crop = torso_crop(frame, player["box"])
                if crop is not None:
                    selected.append(player)
                    crops.append(crop)
            if crops:
                self.attempts += len(crops)
                for player, result in zip(selected, read_numbers(crops)):
                    self.reads += result is not None
                    self.tracks[player["track_id"]].add(sample_index, result[0] if result else None, player.get("team"))
        for player in players:
            player["number"] = self.tracks[player["track_id"]].confirmed
