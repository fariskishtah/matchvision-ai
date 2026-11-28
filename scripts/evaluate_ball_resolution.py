"""Recheck the held-out source clip at production input size using corrected labels."""
import json
from pathlib import Path
import time

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/football_detection/sequence_split/test"
OUTPUT = ROOT / "data/football_detection/corrected_eval"


def convert_label(source: Path, destination: Path) -> None:
    rows = []
    for line in source.read_text().splitlines():
        values = list(map(float, line.split()))
        if len(values) < 5:
            continue
        cls, coords = int(values[0]), values[1:]
        if len(coords) == 4:
            cx, cy, width, height = coords
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs, ys = coords[::2], coords[1::2]
            x1, x2 = max(0, min(xs)), min(1, max(xs))
            y1, y2 = max(0, min(ys)), min(1, max(ys))
            cx, cy, width, height = (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1
        else:
            continue
        if cls in (0, 1, 2) and width > 0 and height > 0:
            rows.append(f"{cls} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}")
    destination.write_text("\n".join(rows) + "\n")


def main() -> None:
    image_dir, label_dir = OUTPUT / "test/images", OUTPUT / "test/labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for image in SOURCE.joinpath("images").glob("*.jpg"):
        target = image_dir / image.name
        if not target.exists():
            target.symlink_to(image.resolve())
        convert_label(SOURCE / "labels" / f"{image.stem}.txt", label_dir / f"{image.stem}.txt")
    data = OUTPUT / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(OUTPUT), "train": "test/images", "val": "test/images",
                                    "test": "test/images", "names": {0: "Ball", 1: "Red_Team", 2: "White_Team"}}))
    model = YOLO(str(ROOT / "models/detector/best.pt"))
    start = time.monotonic()
    metric = model.val(data=str(data), split="test", imgsz=1280, batch=4, device="mps",
                       plots=False, verbose=False, project=str(ROOT / "outputs/diagnostics"), name="eval_1280")
    report = {"images": len(list(image_dir.glob("*.jpg"))), "image_size": 1280,
              "mAP50": float(metric.box.map50), "mAP50_95": float(metric.box.map),
              "ball_precision": float(metric.box.p[0]), "ball_recall": float(metric.box.r[0]),
              "ball_mAP50": float(metric.box.ap50[0]), "ball_mAP50_95": float(metric.box.maps[0]),
              "seconds": round(time.monotonic()-start, 2),
              "note": "Same one-clip test set used in earlier runs; exploratory resolution comparison"}
    target = ROOT / "outputs/diagnostics/evaluation_1280.json"
    target.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
