"""Score player detectors against checked reference boxes.

Usage:
    uv run python scripts/evaluate_player_detectors.py REFERENCE_DIR [--json-out FILE]

REFERENCE_DIR holds frame images, candidates.json (candidate boxes per frame) and
labels.json (which candidates are whole on-pitch players, which to ignore, and how
many players no candidate covered). A prediction counts when it overlaps a checked
player box at IoU >= 0.5; unmatched boxes mostly inside a player are fragments.
"""
import json, sys, time, cv2, numpy as np
from pathlib import Path
from ultralytics import YOLO
from matchvision.product.analysis import MODELS
D = Path(sys.argv[1]); ref = json.load(open(D / "candidates.json")); labels = json.load(open(D / "labels.json"))
PLAYER = {"referee", "red_team", "white_team", "person", "player", "goalkeeper", "goalkeepers"}
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)
def inside(p, v):
    ix = max(0, min(p[2], v[2]) - max(p[0], v[0])); iy = max(0, min(p[3], v[3]) - max(p[1], v[1]))
    return ix * iy / ((p[2]-p[0])*(p[3]-p[1]) + 1e-9)
def score(preds, valid, ignore):
    pairs = sorted(((iou(p, v), i, j) for i, p in enumerate(preds) for j, v in enumerate(valid)), reverse=True)
    used_p, used_v = set(), set()
    for o, i, j in pairs:
        if o < .5: break
        if i in used_p or j in used_v: continue
        used_p.add(i); used_v.add(j)
    rest = [i for i in range(len(preds)) if i not in used_p and not any(iou(preds[i], g) >= .5 for g in ignore)]
    frag = [i for i in rest if any(inside(preds[i], v) >= .6 for v in valid)]
    return len(used_v), len(rest) - len(frag), len(frag)
configs = [(m, int(s)) for m, s in (c.split("@") for c in sys.argv[2].split(","))]
paths = {"players_v1": Path(__file__).resolve().parents[3] / "models/players_v1/players_v1.pt", "yolo11m": Path(str(Path(__file__).resolve().parent / "yolo11m.pt")), "yolo11l": Path(str(Path(__file__).resolve().parent / "yolo11l.pt")), "yolo11x": Path(str(Path(__file__).resolve().parent / "yolo11x.pt")), **{k: v["path"] for k, v in MODELS.items()}, "snmot_pilot": MODELS["football_v5"]["path"].parents[1] / "detector_snmot_pilot/best.pt"}
images = {k: cv2.imread(str(D / v["image"])) for k, v in ref.items()}
rows = []
for name, size in configs:
    model = YOLO(str(paths[name])); model.predict(images["laliga_8.08"], imgsz=size, device="mps", verbose=False)
    tp = fp = fr = total = 0; elapsed = 0.0; per_clip = {}
    for key, frame in images.items():
        cands = ref[key]["candidates"]; lab = labels[key]
        valid = [cands[i] for i in lab["valid"]]; ignore = [cands[i] for i in lab["ignore"]]
        start = time.perf_counter(); r = model.predict(frame, imgsz=size, conf=.25, device="mps", verbose=False)[0]; elapsed += time.perf_counter() - start
        preds = [[round(v) for v in b] for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()) if r.names[int(c)].lower() in PLAYER]
        t, f, g = score(preds, valid, ignore); n = len(valid) + lab["missed"]
        tp += t; fp += f; fr += g; total += n
        clip = ref[key]["clip"]; c = per_clip.setdefault(clip, [0, 0]); c[0] += t; c[1] += n
    row = {"model": name, "imgsz": size, "recall": round(tp / total, 3), "precision": round(tp / max(1, tp + fp + fr), 3),
           "false_boxes": fp, "fragments": fr, "ms_per_frame": round(elapsed / len(images) * 1000),
           "recall_by_clip": {k: round(a / b, 2) for k, (a, b) in per_clip.items()}}
    rows.append(row); print(json.dumps(row))
if "--json-out" in sys.argv:
    json.dump(rows, open(sys.argv[sys.argv.index("--json-out") + 1], "w"), indent=1)
