"""Create the private university package from tracked code and selected local evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]
PRESENTATION = "https://chatgpt.com/space/page_be3f40ac1ecc8191ac40a1f3b29fad22"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package(destination: Path):
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    source_dir = destination / "source"
    source_dir.mkdir(exist_ok=True)
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
    for name in tracked:
        if not name:
            continue
        relative = Path(name.decode())
        target = source_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    selected = {
        "research/MatchVision_AI_Research_Report.pdf": "output/pdf/MatchVision_AI_Research_Report.pdf",
        "models/xg_event_model.joblib": "models/xg/xg_event_model.joblib",
        "models/xg_metrics.json": "models/xg/xg_metrics.json",
        "models/education_cnn_best.pt": "models/education_cnn/best.pt",
        "models/education_cnn_history.json": "models/education_cnn/history.json",
        "models/education_cnn_test_metrics.json": "models/education_cnn/test_metrics.json",
        "models/football_detector_best.pt": "models/detector/best.pt",
        "models/football_detector_metrics.json": "models/detector/results.json",
        "models/football_detector_initial_metrics.json": "models/detector_pilot_v3/results.json",
        "screenshots/video_analysis.png": "output/playwright/video-analysis.png",
        "screenshots/analysis_result.png": "output/playwright/analysis-result.png",
        "screenshots/event_xg.png": "output/playwright/event-xg.png",
    }
    for dest_name, source_name in selected.items():
        source = ROOT / source_name
        if not source.is_file():
            raise FileNotFoundError(source)
        target = destination / dest_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (destination / "PRESENTATION.md").write_text(
        "# MatchVision AI university defense slides\n\n"
        f"Open the nine-slide presentation: {PRESENTATION}\n\n"
        "Use the Slides viewer to download a PowerPoint copy if needed.\n")
    (destination / "SUBMISSION_STATUS.md").write_text(
        "# Submission status\n\nThis is a research pilot, not a verified complete possession system. "
        "Detector ball recall and possession ground-truth evaluation remain insufficient. "
        "Event-data xG is separate from video. The football dataset carries conflicting license labels; "
        "raw images and clips are omitted. Trained weights in this private package should not be republished "
        "until underlying rights are resolved. See source/docs/PROJECT_STATUS.md and source/docs/RESEARCH_REPORT.md.\n")
    entries = []
    for path in sorted(destination.rglob("*")):
        if path.is_file() and not path.name.endswith(".zip") and path.name not in ("PACKAGE_MANIFEST.json", "SHA256SUMS"):
            entries.append({"path": str(path.relative_to(destination)), "bytes": path.stat().st_size,
                            "sha256": sha256(path)})
    (destination / "PACKAGE_MANIFEST.json").write_text(json.dumps(entries, indent=2))
    (destination / "SHA256SUMS").write_text("".join(f"{x['sha256']}  {x['path']}\n" for x in entries))
    zip_path = destination.with_suffix(".zip")
    with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
        for path in sorted(destination.rglob("*")):
            if path.is_file():
                archive.write(path, Path(destination.name) / path.relative_to(destination))
    print(json.dumps({"directory": str(destination), "zip": str(zip_path),
                      "zip_bytes": zip_path.stat().st_size, "sha256": sha256(zip_path),
                      "files": len(entries)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    package(args.destination)
