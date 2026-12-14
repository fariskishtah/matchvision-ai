"""Extra ball configurations on the hand-labelled reference, scored by the project's own evaluator."""
import json, math, sys, time
from pathlib import Path
import cv2
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_ball_detectors as E

REF = Path.home() / "Developer/matchvision-media/reference/ball"
frames = json.load(open(REF / "candidates.json"))
labels = {k: v for k, v in json.load(open(REF / "labels.json")).items() if not k.startswith("_") and v != "unclear"}
images = {k: cv2.imread(str(REF / frames[k]["image"])) for k in labels}
want = sys.argv[1].split(",")
models = {}
def get(name):
    if name not in models:
        path = {"sn": ROOT / "models/detector_snmot_ball/best.pt", "coco_n": ROOT / "yolo11n.pt", "coco_m": ROOT / "models/coco_medium/yolo11m.pt", "bv1": ROOT / "models/ball_v1/ball_v1.pt"}.get(name, name)
        models[name] = YOLO(str(path))
    return models[name]
CLS = {"sn": [1], "bv1": [0]}
def run(spec, image):
    # spec: model@size[:tiles][:aug]
    name, rest = spec.split("@"); parts = rest.split(":"); size = int(parts[0])
    m = get(name); classes = CLS.get(name, [32])
    if "aug" in parts:
        r = m.predict(image, imgsz=size, conf=.01, classes=classes, augment=True, verbose=False, device="mps")[0]
        return [((b[0]+b[2])/2, (b[1]+b[3])/2, max(b[2]-b[0], b[3]-b[1]), c) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    return E.predict(m, classes, image, size, "tiles" in parts)
results = {}
for spec in want:
    preds, t = {}, time.perf_counter()
    for key, image in images.items():
        if "+" in spec:
            out = []
            for sub in spec.split("+"):
                for p in run(sub, image):
                    if all(math.hypot(p[0]-o[0], p[1]-o[1]) > 8 for o in out): out.append(p)
            preds[key] = out
        else:
            preds[key] = run(spec, image)
    results[spec] = {"ms_per_frame": round((time.perf_counter()-t)/len(images)*1000, 1), "predictions": preds}
for tag, row in E.score(results, frames, labels).items():
    print(f"{tag:40s} {row['ms_per_frame']:6.0f}ms " + "  ".join(f"t{t}: rec {row[str(t)]['recall']:.2f} top1 {row[str(t)]['top1']:.2f} fp {row[str(t)]['fp_per_frame']:.2f}" for t in E.THRESHOLDS[:3]), flush=True)
