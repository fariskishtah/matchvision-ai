"""Untrusted local upload validation and bounded FFprobe/FFmpeg helpers."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess


ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = 2 * 1024**3
MIN_FREE_BYTES = 2 * 1024**3


class VideoError(ValueError):
    pass


def probe_video(path: Path) -> dict:
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise VideoError("Supported formats: MP4, MOV, MKV, WEBM")
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,width,height,avg_frame_rate,codec_name",
             "-of", "json", str(path)], capture_output=True, text=True, timeout=20, check=True,
        )
        payload = json.loads(result.stdout)
        stream = next(s for s in payload.get("streams", []) if s.get("codec_type") == "video")
        duration = float(payload["format"]["duration"])
        width, height = int(stream["width"]), int(stream["height"])
        numerator, denominator = map(int, stream["avg_frame_rate"].split("/"))
        fps = numerator / denominator
    except (subprocess.SubprocessError, ValueError, KeyError, StopIteration, ZeroDivisionError) as exc:
        raise VideoError("File is not a readable video") from exc
    if not 0 < duration <= 4 * 3600 or not 0 < fps <= 120 or width < 160 or height < 90:
        raise VideoError("Video duration, frame rate, or resolution is unsupported")
    if width * height > 7680 * 4320:
        raise VideoError("Video resolution exceeds the safety limit")
    return {"duration": duration, "width": width, "height": height, "fps": fps,
            "codec": stream.get("codec_name", "unknown")}


def check_storage(directory: Path, incoming_bytes: int) -> None:
    free = shutil.disk_usage(directory).free
    if incoming_bytes > MAX_UPLOAD_BYTES:
        raise VideoError("Video exceeds the 2 GiB local upload limit")
    if free - incoming_bytes < MIN_FREE_BYTES:
        raise VideoError("Insufficient free disk space; keep at least 2 GiB available")


def make_browser_video(source: Path, destination: Path) -> Path:
    """Copy browser-ready H.264 or transcode other codecs with a bounded process."""
    info = probe_video(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() == ".mp4" and info["codec"] == "h264":
        shutil.copyfile(source, destination)
        return destination
    timeout = max(60, min(1800, int(info["duration"] * 8)))
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source),
                        "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "25", "-c:a", "aac", "-movflags", "+faststart", str(destination)],
                       capture_output=True, text=True, timeout=timeout, check=True)
    except (subprocess.SubprocessError, OSError) as exc:
        destination.unlink(missing_ok=True)
        raise VideoError("Could not convert video for browser playback") from exc
    return destination
