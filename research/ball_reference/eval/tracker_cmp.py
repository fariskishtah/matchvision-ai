"""Share of detected players (conf>=.25) that the tracker outputs, ByteTrack vs BoT-SORT with camera-motion compensation."""
import sys
from pathlib import Path
from types import SimpleNamespace
import cv2, numpy as np, yaml
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.bot_sort import BOTSORT
ROOT = Path(__file__).resolve().parents[3]
video, start, seconds = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
m = YOLO(str(ROOT / "models/coco_medium/yolo11m.pt"))
base = yaml.safe_load((ROOT / "configs/bytetrack_small_ball.yaml").read_text())
bot = {**base, "tracker_type": "botsort", "gmc_method": "sparseOptFlow", "proximity_thresh": .5, "appearance_thresh": .8, "with_reid": False, "model": "auto"}
trackers = {"bytetrack": BYTETracker(SimpleNamespace(**base)), "botsort+gmc": BOTSORT(SimpleNamespace(**bot)),
            "botsort+gmc m.9": BOTSORT(SimpleNamespace(**{**bot, "match_thresh": .9})),
            "botsort+gmc m.9 buf40": BOTSORT(SimpleNamespace(**{**bot, "match_thresh": .9, "track_buffer": 40})),
            "bytetrack m.95": BYTETracker(SimpleNamespace(**{**base, "match_thresh": .95}))}
cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS); cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
det_total = 0; out = {k: 0 for k in trackers}; n = 0
for i in range(int(seconds * fps)):
    ok, frame = cap.read()
    if not ok: break
    if i % 2: continue
    r = m.predict(frame, imgsz=1280, conf=.25, classes=[0], device="mps", verbose=False)[0]
    boxes = r.boxes.cpu().numpy(); det_total += len(boxes); n += 1
    for k, t in trackers.items():
        out[k] += len(t.update(boxes, frame))
print(f"samples {n}, detections/sample {det_total/n:.1f}")
for k, v in out.items(): print(f"{k:16s} shown/sample {v/n:.1f}  ({v/max(1,det_total):.0%} of detections)")
