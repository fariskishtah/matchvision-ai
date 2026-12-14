"""Single-class ball detector from four open broadcast and amateur ball sets."""
import json, random, shutil, subprocess, sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3", "huggingface_hub"], check=True)
from huggingface_hub import snapshot_download
from ultralytics import YOLO

WORK, OUT = Path("/kaggle/working"), Path("/tmp/ball")
for split in ("train", "val", "test"):
    (OUT / split / "images").mkdir(parents=True, exist_ok=True)
    (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
counts = {}


def add(source: str, image: Path, label: Path | None, split: str, ball_classes: set[int]) -> None:
    lines = []
    if label is not None and label.is_file():
        for line in label.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5 and int(float(parts[0])) in ball_classes:
                lines.append("0 " + " ".join(parts[1:]))
    name = f"{source}__{image.stem}{image.suffix}"
    target = OUT / split / "images" / name
    if not target.exists():
        target.symlink_to(image)
    (OUT / split / "labels" / f"{source}__{image.stem}.txt").write_text("\n".join(lines))
    counts[(source, split)] = counts.get((source, split), 0) + 1


def roboflow(repo: str, source: str, classes: set[int]) -> None:
    data = Path(snapshot_download(repo, repo_type="dataset", local_dir=f"/tmp/{source}")) / "data"
    for split, target in (("train", "train"), ("valid", "val"), ("test", "test")):
        for image in (data / split / "images").glob("*"):
            add(source, image, data / split / "labels" / f"{image.stem}.txt", target, classes)


roboflow("martinjolif/football-ball-detection", "rf_ball", {0})
roboflow("martinjolif/football-player-detection", "rf_players", {0})
b2b = Path(snapshot_download("Totorotibo84/box2boxcam-football-ball-detection-dataset", repo_type="dataset",
                             local_dir="/tmp/b2b", allow_patterns=["images/*", "labels/*", "*.yaml"]))
for split, target in (("train", "train"), ("val", "val"), ("test", "test")):
    for image in (b2b / "images" / split).glob("*"):
        add("b2b", image, b2b / "labels" / split / f"{image.stem}.txt", target, {0})
tiago = next(Path("/kaggle/input").rglob("ball_annotated_3k_yolov5"), None)
if tiago is not None:
    for split, target in (("train", "train"), ("valid", "val"), ("test", "test")):
        for image in (tiago / split / "images").glob("*"):
            add("tiago", image, tiago / split / "labels" / f"{image.stem}.txt", target, {0, 1})
print(json.dumps({f"{k[0]}/{k[1]}": v for k, v in sorted(counts.items())}, indent=1))
(OUT / "ball.yaml").write_text(f"path: {OUT}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: ball\n")

model = YOLO("yolo11m.pt")
model.train(data=str(OUT / "ball.yaml"), imgsz=1280, epochs=45, patience=12, batch=6, device=0,
            project="/tmp/runs", name="ball", cos_lr=True, close_mosaic=8, scale=.4, degrees=0,
            fliplr=.5, hsv_s=.5, hsv_v=.35, workers=4, plots=False)
best = Path("/tmp/runs/ball/weights/best.pt")
shutil.copy(best, WORK / "ball_v1.pt")
metrics = {"images": {f"{k[0]}/{k[1]}": v for k, v in counts.items()}}
for split in ("val", "test"):
    r = YOLO(str(best)).val(data=str(OUT / "ball.yaml"), split=split, imgsz=1280, batch=6, device=0, plots=False)
    metrics[split] = {"map50": float(r.box.map50), "map50_95": float(r.box.map), "precision": float(r.box.mp), "recall": float(r.box.mr)}
(WORK / "ball_v1_metrics.json").write_text(json.dumps(metrics, indent=1))
print(json.dumps(metrics, indent=1))
