"""Time-weighted possession from the effective sampled-frame timeline."""
from itertools import groupby


def possession_intervals(frames: list[dict], end_seconds: float, sample_seconds: float) -> list[dict]:
    intervals = []
    for (state, reviewed), group in groupby(
        enumerate(frames),
        key=lambda item: (item[1]["possession"], item[1]["possession_reason"] == "manual_review"),
    ):
        first_index, first = next(group)
        last_index, last = first_index, first
        for last_index, last in group:
            pass
        end = (frames[last_index + 1]["time_seconds"] if last_index + 1 < len(frames)
               else min(end_seconds, last["time_seconds"] + sample_seconds))
        start = first["time_seconds"]
        if end > start:
            intervals.append({"start": start, "end": end, "duration": round(end - start, 6),
                              "state": state, "reviewed": reviewed, "frames": last_index - first_index + 1})
    return intervals
