"""Temporal context for the ball labels left as "check": detections on neighbouring frames, support per candidate,
and a strip sheet (t-8 .. t+8) per candidate so a moving ball can be told from a static look-alike.
usage: resolve_checks.py REF2_DIR"""
import json, sys, cv2, numpy as np
from pathlib import Path
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parents[3]
ref = Path(sys.argv[1]); cands = json.load(open(ref / "candidates.json")); labels = json.load(open(ref / "labels.json"))
models = {"sn": (YOLO(str(ROOT / "models/detector_snmot_ball/best.pt")), [1]), "cm": (YOLO(str(ROOT / "models/coco_medium/yolo11m.pt")), [32])}
OFFS = [-12, -8, -6, -4, -2, 2, 4, 6, 8, 12]
SHOW = [-8, -4, 0, 4, 8]

def detect(f):
    H, W = f.shape[:2]; out = []
    for tag, (m, cls) in models.items():
        runs = [(f, 0, 1280)]
        if tag == "sn":
            side = min(H, 1088)
            runs += [(f[:side, x0:x0 + side], x0, side) for x0 in sorted({0, (W - side) // 2, W - side})]
        for img, ox, size in runs:
            r = m.predict(img, imgsz=size, conf=.02, classes=cls, verbose=False, device="mps")[0]
            for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                out.append((ox + (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]), c))
    return out

def crop(f, x, y, r):
    x, y = round(x), round(y)
    pad = cv2.copyMakeBorder(f, r, r, r, r, cv2.BORDER_CONSTANT)
    return cv2.resize(pad[y:y + 2 * r, x:x + 2 * r], (170, 170), interpolation=cv2.INTER_CUBIC)

ctx = {}
for key, v in labels.items():
    if v != "check": continue
    info = cands[key]; fn = info["frame"]
    cap = cv2.VideoCapture(str(ROOT / f"data/product.nosync/matches/{info['match_id']}/upload.mp4"))
    frames = {}
    for o in sorted(set(OFFS + SHOW)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn + o); ok, f = cap.read()
        if ok: frames[o] = f
    dets = {o: detect(frames[o]) for o in OFFS if o in frames}
    rows = []
    for i, d in enumerate(info["candidates"]):
        support, track = 0, {0: (d["x"], d["y"])}
        for o, ds in dets.items():
            rad = 14 + 4 * abs(o)
            near = [q for q in ds if abs(q[0] - d["x"]) < rad and abs(q[1] - d["y"]) < rad]
            if near:
                support += 1; q = max(near, key=lambda q: q[3]); track[o] = (q[0], q[1])
        rows.append({"i": i, "support": support, "score": max(d["scores"].values()), "track": track, "size": d["size"]})
    rows.sort(key=lambda r: (-r["support"], -r["score"]))
    ctx[key] = [{k: r[k] for k in ("i", "support", "score")} for r in rows]
    top = rows[:5]
    f0 = frames[0]; s = 960 / f0.shape[1]; vis = cv2.resize(f0, (960, round(f0.shape[0] * s)))
    for r in top:
        x, y = info["candidates"][r["i"]]["x"], info["candidates"][r["i"]]["y"]
        cv2.circle(vis, (round(x * s), round(y * s)), 11, (0, 255, 255), 1)
        cv2.putText(vis, str(r["i"]), (round(x * s) + 9, round(y * s) - 6), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 2)
    strips = []
    for r in top:
        rad = max(45, round(r["size"] * 4)); tiles = []
        for o in SHOW:
            if o not in frames: tiles.append(np.zeros((170, 170, 3), np.uint8)); continue
            near = min(r["track"], key=lambda k: abs(k - o)); x, y = r["track"][near]
            t = crop(frames[o], x, y, rad)
            if o == 0: cv2.circle(t, (85, 85), 22, (0, 255, 255), 1)
            tiles.append(t)
        label = np.zeros((170, 110, 3), np.uint8)
        cv2.putText(label, f"#{r['i']}", (6, 60), cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 255, 255), 2)
        cv2.putText(label, f"sup {r['support']}", (6, 100), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        cv2.putText(label, f"{r['score']:.2f}", (6, 130), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        strips.append(np.hstack([label] + tiles))
    grid = np.vstack(strips) if strips else np.zeros((10, 960, 3), np.uint8)
    grid = cv2.resize(grid, (960, round(grid.shape[0] * 960 / grid.shape[1])))
    cv2.imwrite(str(ref / f"{key}_ctx.jpg"), np.vstack([vis, grid]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(key, ctx[key][:4], flush=True)
json.dump(ctx, open(ref / "check_context.json", "w"), indent=1)
