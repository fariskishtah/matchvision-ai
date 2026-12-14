"""Verify, cut and analyze authorized broadcast clips listed in a manifest.

Usage:
    uv run python scripts/ingest_broadcast_clips.py MANIFEST.json [--api http://127.0.0.1:8765]
        [--media-dir ~/Developer/matchvision-media] [--dry-run] [--device mps]

The manifest is a JSON list. Each entry describes one competition clip:

    {"competition": "English Premier League", "team_a": "Chelsea", "team_b": "Manchester United",
     "color_a": "#1f3fbf", "color_b": "#d81f2a", "match_date": "2024-04-04",
     "source_url": "...", "permission_basis": "who allowed local processing, and how",
     "file": "/path/to/source.mp4", "slice_start": "00:31:10", "slice_end": "00:39:10",
     "match_clock": "29:40-37:40 first half"}

An entry without a permission basis is refused. The source is never modified. The
slice is re-encoded to H.264 MP4 in MEDIA_DIR/clips (outside the repository and
iCloud), probed, decoded at its start, middle and end, then uploaded through the
normal API and queued for analysis. A provenance record is written beside each clip
and a run summary to MEDIA_DIR/ingest_report_<manifest name>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

MIN_SECONDS, MAX_SECONDS = 5 * 60, 10 * 60
DATALESS = 0x40000000  # macOS SF_DATALESS: iCloud evicted the bytes; reads would block


def seconds(value: str | float | int) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    total = 0.0
    for part in value.split(":"):
        total = total * 60 + float(part)
    return total


def probe(path: Path) -> dict:
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,avg_frame_rate:format=duration,size", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    data = json.loads(output)
    stream = data["streams"][0]
    numerator, denominator = stream["avg_frame_rate"].split("/")
    return {"codec": stream["codec_name"], "width": stream["width"], "height": stream["height"],
            "fps": round(float(numerator) / float(denominator or 1), 3),
            "duration": round(float(data["format"]["duration"]), 3), "bytes": int(data["format"]["size"])}


def decodes_at(path: Path, at: float) -> bool:
    result = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(path), "-frames:v", "1",
                             "-f", "null", "-"], capture_output=True, text=True)
    return result.returncode == 0 and not result.stderr.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def slug(entry: dict) -> str:
    text = f"{entry['competition']}-{entry['team_a']}-{entry['team_b']}-{entry.get('match_date', '')}"
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:90]


def prepare(entry: dict, clips_dir: Path) -> dict:
    for key in ("competition", "team_a", "team_b", "source_url", "file", "slice_start", "slice_end"):
        if not str(entry.get(key, "")).strip():
            raise ValueError(f"missing {key}")
    if not str(entry.get("permission_basis", "")).strip():
        raise ValueError("missing permission_basis: record who allowed local processing before ingesting")
    source = Path(entry["file"]).expanduser()
    if not source.is_file():
        raise FileNotFoundError(source)
    if getattr(source.stat(), "st_flags", 0) & DATALESS:
        raise ValueError(f"{source} is an iCloud placeholder; download it first (brctl download) or move it outside iCloud")
    start, end = seconds(entry["slice_start"]), seconds(entry["slice_end"])
    source_info = probe(source)
    if not 0 <= start < end <= source_info["duration"] + .5:
        raise ValueError(f"slice {start}-{end} s is outside the {source_info['duration']} s source")
    warnings = []
    if not MIN_SECONDS <= end - start <= MAX_SECONDS:
        warnings.append(f"slice is {end - start:.0f} s; the target is 5-10 minutes")
    if source_info["height"] < 720:
        warnings.append(f"source is {source_info['height']}p")

    clip = clips_dir / f"{slug(entry)}.mp4"
    if not clip.exists():
        temporary = clip.with_suffix(".partial.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(source),
                        "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                        str(temporary)], check=True)
        temporary.rename(clip)
    info = probe(clip)
    checks = {name: decodes_at(clip, at) for name, at in
              (("start", 0.0), ("middle", info["duration"] / 2), ("end", max(0.0, info["duration"] - 1)))}
    if not all(checks.values()):
        raise ValueError(f"decode failed: {checks}")
    if abs(info["duration"] - (end - start)) > 1.0:
        raise ValueError(f"clip is {info['duration']} s, expected {end - start:.1f} s")
    record = {
        "competition": entry["competition"], "teams": [entry["team_a"], entry["team_b"]],
        "match_date": entry.get("match_date"), "source_url": entry["source_url"],
        "permission_basis": entry["permission_basis"], "source_file": str(source), "source": source_info,
        "source_timestamps": [entry["slice_start"], entry["slice_end"]], "match_clock": entry.get("match_clock"),
        "clip_file": str(clip), "clip": info, "clip_sha256": sha256(clip), "decode_checks": checks,
        "warnings": warnings, "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    clip.with_suffix(".provenance.json").write_text(json.dumps(record, indent=2))
    return record


def submit(record: dict, entry: dict, api: str, device: str) -> dict:
    import httpx

    clip = Path(record["clip_file"])
    with clip.open("rb") as handle, httpx.Client(base_url=api, timeout=None) as client:
        response = client.post("/api/matches", data={
            "title": f"{entry['competition']} · {entry['team_a']} v {entry['team_b']}"[:120],
            "team_a": entry["team_a"], "team_b": entry["team_b"],
            "competition": entry["competition"],
            "color_a": entry.get("color_a", "#d74a52"), "color_b": entry.get("color_b", "#e6e9ed"),
            "match_date": entry.get("match_date") or "", "match_type": "eleven_a_side",
        }, files={"file": (clip.name, handle, "video/mp4")})
        response.raise_for_status()
        match_id = response.json()["match"]["id"]
        queued = client.post(f"/api/matches/{match_id}/analyze", json={"device": device})
        queued.raise_for_status()
    return {"match_id": match_id, "job_id": queued.json()["job_id"],
            "link": f"{api}/#/match/{match_id}/Studio"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--api", default="http://127.0.0.1:8765")
    parser.add_argument("--media-dir", type=Path, default=Path("~/Developer/matchvision-media").expanduser())
    parser.add_argument("--device", default="mps", choices=("cpu", "mps"))
    parser.add_argument("--dry-run", action="store_true", help="verify and cut only; do not upload")
    args = parser.parse_args()
    clips_dir = args.media_dir.expanduser() / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for entry in json.loads(args.manifest.read_text()):
        label = f"{entry.get('competition')} · {entry.get('team_a')} v {entry.get('team_b')}"
        try:
            record = prepare(entry, clips_dir)
            if not args.dry_run:
                record["matchvision"] = submit(record, entry, args.api, args.device)
            results.append({"label": label, "status": "ok", **record})
            print(f"OK      {label}: {record['clip_file']}", *record["warnings"], sep="\n        ")
        except Exception as error:  # report every entry, then continue with the rest
            results.append({"label": label, "status": "blocked", "error": str(error)})
            print(f"BLOCKED {label}: {error}")
    (args.media_dir.expanduser() / f"ingest_report_{args.manifest.stem}.json").write_text(json.dumps(results, indent=2))
    sys.exit(0 if all(item["status"] == "ok" for item in results) else 1)


if __name__ == "__main__":
    main()
