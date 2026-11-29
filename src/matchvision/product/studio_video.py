"""Render the same timed telestration for playback and exported footage."""
from __future__ import annotations

from io import BytesIO
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
import time

from fastapi import HTTPException
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageDraw, ImageFont
from starlette.background import BackgroundTask

from .db import DATA_DIR
from .studio import Ref, list_items, router, studio_match
from .video import VideoError, check_storage


_export_lock = Lock()


def drawing_size(match: dict) -> tuple[int, int]:
    scale = min(1, 1280 / match["width"], 1080 / match["height"])
    return tuple(max(2, round(match[key] * scale / 2) * 2) for key in ("width", "height"))


def paint(item: dict, size: tuple[int, int]) -> Image.Image:
    w, h = size
    image = Image.new("RGBA", size)
    canvas = ImageDraw.Draw(image)
    points = [(round(x * (w - 1)), round(y * (h - 1))) for x, y in item["points"]]
    width = max(1, round(w * item["thickness"]))
    color = tuple(bytes.fromhex(item["color"][1:]))
    shape = item["shape"]
    if shape == "label":
        font = ImageFont.load_default(size=max(12, width * 3))
        text = item["label"]
        x0, _, x1, bottom = canvas.textbbox((0, 0), text, font=font)
        x = max(2, min(points[0][0], w - (x1 - x0) - 6))
        y = max(2, min(points[0][1], h - bottom - 5))
        canvas.rectangle((x - 2, y - 2, min(w, x + x1 + 3), y + bottom + 3), fill=(12, 24, 32, 225))
        canvas.text((x, y), text, font=font, fill=color)
    elif shape in {"ellipse", "zone", "spotlight"}:
        (x0, y0), (x1, y1) = points
        box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if shape == "spotlight":
            canvas.rectangle((0, 0, w, h), fill=(9, 16, 20, 160))
            canvas.ellipse(box, outline=color, width=width, fill=(0, 0, 0, 0))
        else:
            draw_area = canvas.ellipse if shape == "ellipse" else canvas.rectangle
            draw_area(box, outline=color, width=width, fill=(*color, 48))
    else:
        if shape == "curve":
            first, control, last = points
            points = [
                tuple(round((1 - t)**2 * a + 2 * t * (1 - t) * b + t**2 * c)
                      for a, b, c in zip(first, control, last))
                for t in (index / 64 for index in range(65))
            ]
        canvas.line(points, fill=color, width=width, joint="curve")
        if shape in {"arrow", "curve"}:
            x1, y1 = points[-1]
            if shape == "curve":
                x0, y0 = control if control != points[-1] else first
            else:
                x0, y0 = points[0]
            angle = math.atan2(y1 - y0, x1 - x0)
            length = min(sum(math.dist(a, b) for a, b in zip(points, points[1:])), width * 5)
            head = [(x1 - length * math.cos(angle + side), y1 - length * math.sin(angle + side))
                    for side in (-.55, .55)]
            canvas.polygon([(x1, y1), *head], fill=color)
    return image


@router.get("/drawings/{item_id}.png")
def drawing_preview(match_id: str, item_id: Ref) -> Response:
    match = studio_match(match_id)
    item = next((item for item in list_items(match_id) if item["id"] == item_id and item["kind"] == "drawing"), None)
    if not item:
        raise HTTPException(404, "Drawing not found")
    output = BytesIO()
    paint(item, drawing_size(match)).save(output, format="PNG")
    return Response(output.getvalue(), media_type="image/png", headers={"Cache-Control": "no-cache"})


def _ffmpeg(options: list[str], deadline: float) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *options],
                   check=True, capture_output=True, timeout=max(.1, deadline - time.monotonic()))


def _render_clip(source: Path, clip: dict, drawings: list[dict], size: tuple[int, int],
                 destination: Path, deadline: float) -> None:
    start, end = clip["start"], clip["end"]
    w, h = size
    filters = [f"[0:v]scale={w}:{h},setsar=1,fps=30,setpts=PTS-STARTPTS[base]"]
    current = "[base]"
    args = ["-ss", f"{start:.6f}", "-i", str(source)]
    active = [drawing for drawing in drawings
              if clip["drawings"] and drawing["visible"] and drawing["start"] < end and drawing["end"] > start]
    if len(active) > 32:
        raise HTTPException(422, "Shorten the clip or hide drawings to keep up to 32 layers per export.")
    for index, drawing in enumerate(active, 1):
        image = destination.with_name(f"{drawing['id']}.png")
        if not image.is_file():
            paint(drawing, size).save(image)
        args += ["-i", str(image)]
        first = max(0, drawing["start"] - start)
        last = min(end, drawing["end"]) - start
        label = f"[layer{index}]"
        filters.append(f"{current}[{index}:v]overlay=enable='gte(t,{first:.6f})*lt(t,{last:.6f})'{label}")
        current = label
    _ffmpeg([*args, "-t", f"{end-start:.6f}", "-filter_complex_threads", "1",
             "-filter_complex", ";".join(filters), "-map", current, "-map", "0:a:0?",
             "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(destination)], deadline)


@router.get("/exports/{item_id}.mp4")
def export_workspace_video(match_id: str, item_id: Ref) -> FileResponse:
    match = studio_match(match_id)
    items = list_items(match_id)
    by_id = {item["id"]: item for item in items}
    requested = by_id.get(item_id)
    if not requested or requested["kind"] not in {"clip", "playlist"}:
        raise HTTPException(404, "Clip or playlist not found")
    clips = [requested] if requested["kind"] == "clip" else [by_id[ref] for ref in requested["clips"]]
    if not clips:
        raise HTTPException(422, "Add at least one clip before export")
    duration = sum(clip["end"] - clip["start"] for clip in clips)
    if duration > 600:
        raise HTTPException(422, "The edited playlist exceeds 10 minutes")
    source = Path(match["original_path"]).resolve()
    if not source.is_relative_to(DATA_DIR) or not source.is_file():
        raise HTTPException(404, "Source video is missing")
    drawings = sorted((item for item in items if item["kind"] == "drawing"), key=lambda item: item["layer"])
    if not _export_lock.acquire(blocking=False):
        raise HTTPException(409, "Another studio video is rendering. Try again when it completes.")
    temporary = None
    try:
        check_storage(source.parent, max(64 * 1024**2, round(duration * 2 * 1024**2)))
        temporary = TemporaryDirectory(prefix=".studio-", dir=source.parent)
        folder = Path(temporary.name)
        output = folder / "export.mp4"
        deadline = time.monotonic() + min(300, max(45, duration * 3))
        if len(clips) == 1:
            _render_clip(source, clips[0], drawings, drawing_size(match), output, deadline)
        else:
            names = []
            for index, clip in enumerate(clips):
                name = f"part-{index}.mp4"
                _render_clip(source, clip, drawings, drawing_size(match), folder / name, deadline)
                names.append(name)
            manifest = folder / "concat.txt"
            manifest.write_text("".join(f"file '{name}'\n" for name in names))
            _ffmpeg(["-f", "concat", "-safe", "1", "-i", str(manifest), "-c", "copy", "-movflags",
                     "+faststart", str(output)], deadline)
    except VideoError as exc:
        if temporary:
            temporary.cleanup()
        raise HTTPException(507, str(exc)) from exc
    except Exception as exc:
        if temporary:
            temporary.cleanup()
        if isinstance(exc, (OSError, subprocess.SubprocessError)):
            raise HTTPException(500, "Could not render the requested studio video") from exc
        raise
    finally:
        _export_lock.release()
    return FileResponse(output, media_type="video/mp4", filename=f"{requested['kind']}-{item_id[:8]}.mp4",
                        background=BackgroundTask(temporary.cleanup))
