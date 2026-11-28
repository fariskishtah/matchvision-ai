"""Compare ball confidence on short, private source videos without inventing ground truth."""
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
model = YOLO(str(ROOT / "models/detector/best.pt"))
output = {}
for video in sorted((ROOT / "data/football_detection").glob("[1-4].mp4")):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows = []
    for frame_no in range(0, min(n, int(fps * 30)), int(fps)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok:
            continue
        result = model.predict(frame, conf=0.01, imgsz=1280, verbose=False)[0]
        balls = [float(result.boxes.conf[i]) for i in range(len(result.boxes))
                 if int(result.boxes.cls[i]) == 0]
        rows.append({"time": round(frame_no / fps, 2), "ball_confidences": balls,
                     "players": sum(int(c) in (1, 2) for c in result.boxes.cls)})
    cap.release()
    output[video.name] = {
        "sampled_frames": len(rows),
        "ball_frames_by_threshold": {str(t): sum(any(c >= t for c in row["ball_confidences"]) for row in rows)
                                     for t in (0.01, 0.03, 0.05, 0.1, 0.25)},
        "rows": rows,
    }
target = ROOT / "outputs/diagnostics/ball_confidence_1280.json"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(output, indent=2))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in output.items()}, indent=2))
