"""Player / goalkeeper / referee / ball detector on broadcast frames (Roboflow football-player-detection)."""
import json, shutil, subprocess, sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3", "huggingface_hub"], check=True)
from huggingface_hub import snapshot_download
from ultralytics import YOLO

WORK = Path("/kaggle/working")
root = Path(snapshot_download("martinjolif/football-player-detection", repo_type="dataset", local_dir="/tmp/players"))
data = root / "data"
(data / "train.yaml").write_text(
    f"path: {data}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
    "names:\n  0: ball\n  1: goalkeeper\n  2: player\n  3: referee\n")
model = YOLO("yolo11m.pt")
model.train(data=str(data / "train.yaml"), imgsz=1280, epochs=150, patience=40, batch=6, device=0,
            project="/tmp/runs", name="players", cos_lr=True, close_mosaic=15, mosaic=1.0, scale=.5,
            degrees=0, fliplr=.5, hsv_h=.015, hsv_s=.6, hsv_v=.4, workers=4, plots=False)
best = Path("/tmp/runs/players/weights/best.pt")
shutil.copy(best, WORK / "players_v1.pt")
metrics = {}
for split in ("val", "test"):
    result = YOLO(str(best)).val(data=str(data / "train.yaml"), split=split, imgsz=1280, batch=6, device=0, plots=False)
    metrics[split] = {"map50": float(result.box.map50), "map50_95": float(result.box.map),
                      "per_class_map50": {result.names[i]: float(v) for i, v in enumerate(result.box.ap50)}}
(WORK / "players_v1_metrics.json").write_text(json.dumps(metrics, indent=1))
print(json.dumps(metrics, indent=1))
