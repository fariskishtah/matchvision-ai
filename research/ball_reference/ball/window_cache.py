"""Cache raw detections for a window of pipeline samples around every labelled reference frame,
so ball-selection logic can be compared offline. One cache file per model.
usage: window_cache.py MODEL_TAG [HALF_WINDOW]
  MODEL_TAG: sn (soccernet_broadcast @1280, all classes) | cm (coco_medium @1280, person+sports ball)
             | bv1 / bv2 (models/ball_v1|v2 @1280 and native tiles)"""
import json, sys, time, cv2
from pathlib import Path
from ultralytics import YOLO
sys.path.insert(0, str(Path(__file__).parent))
import ball_recall as br
ROOT = br.ROOT
tag = sys.argv[1]; half = int(sys.argv[2]) if len(sys.argv) > 2 else 30; stride = 2
spec = {"sn": ("models/detector_snmot_ball/best.pt", None, .02, False), "cm": ("models/coco_medium/yolo11m.pt", [0, 32], .02, False),
        "bv1": ("models/ball_v1/ball_v1.pt", None, .02, True), "bv2": ("models/ball_v2/ball_v2.pt", None, .02, True)}[tag]
model = YOLO(str(ROOT / spec[0]))
out_path = Path(__file__).parent / f"window_{tag}.json"
cache = json.load(open(out_path)) if out_path.exists() else {}
refs = br.reference()
start = time.time()
for n, ref in enumerate(refs):
    if ref["key"] in cache: continue
    cap = cv2.VideoCapture(str(ROOT / f"data/product.nosync/matches/{br.MATCH[ref['clip']]}/upload.mp4"))
    first = max(0, ref["frame"] - half * stride)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    samples = {}
    fn = first
    while fn <= ref["frame"] + half * stride:
        ok, f = cap.read()
        if not ok: break
        if (fn - ref["frame"]) % stride == 0:
            H, W = f.shape[:2]
            runs = [(f, 0, 1280)]
            if spec[3]:
                side = min(H, 1088)
                runs += [(f[:side, x0:x0 + side], x0, side) for x0 in sorted({0, (W - side) // 2, W - side})]
            dets = []
            for img, ox, size in runs:
                r = model.predict(img, imgsz=size, conf=spec[2], classes=spec[1], verbose=False, device="mps")[0]
                for c, b, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                    dets.append([int(c), round(b[0] + ox, 1), round(b[1], 1), round(b[2] + ox, 1), round(b[3], 1), round(s, 4)])
            samples[str(fn - ref["frame"])] = dets
            if fn == ref["frame"]: samples["_size"] = [W, H]
        fn += 1
    cache[ref["key"]] = samples
    if n % 5 == 0:
        json.dump(cache, open(out_path, "w"))
        print(f"{n + 1}/{len(refs)} {ref['key']} {time.time() - start:.0f}s", flush=True)
json.dump(cache, open(out_path, "w"))
print("done", len(cache))
