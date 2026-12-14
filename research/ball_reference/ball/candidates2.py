"""Second ball reference: random live frames from each analysed video, candidates from every ball model we have, compact sheets for labelling by eye.
usage: candidates2.py OUT_DIR"""
import json, random, sqlite3, sys, cv2, numpy as np
from pathlib import Path
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parents[3]
VIDEOS = {  # name: (match id, frames to label, quality group)
    "laliga": ("01e8aa5dd44c4a31901daf044e3a174a", 16, "good"), "efl": ("9286ca48d49c4e1ca50598c19a397896", 16, "good"),
    "dortmund": ("f0c3af5a590f4bd786d93a622c57d21a", 20, "good"), "chelsea": ("b1ff205f6af842a2ad0e8d5919bc60fc", 20, "good"),
    "clasico": ("75fe300370254b28a704585880db76f9", 20, "good"),
    "egypt": ("421c38a76fc44466806f8b5cc1bf9059", 10, "low"), "caf": ("743a00805193406bba08b4fdab9521dc", 10, "low"),
    "ucl": ("f7ce755109754f63871d24695e3aa901", 10, "low")}
out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
db = sqlite3.connect(f"file:{ROOT}/data/product.nosync/matchvision.sqlite3?mode=ro", uri=True)
old = json.load(open(Path.home() / "Developer/matchvision-media/reference/ball/candidates.json"))
models = {"sn": (YOLO(str(ROOT / "models/detector_snmot_ball/best.pt")), [1]), "cm": (YOLO(str(ROOT / "models/coco_medium/yolo11m.pt")), [32])}
for name, path in (("bv1", ROOT / "models/ball_v1/ball_v1.pt"), ("bv2", ROOT / "models/ball_v2/ball_v2.pt")):
    if path.exists():
        models[name] = (YOLO(str(path)), [0])
def predict(f):
    H, W = f.shape[:2]; found = []
    for tag, (m, cls) in models.items():
        runs = [(f, 0, 0, 1280)]
        if tag in ("sn", "bv2"):  # native-resolution tiles as well
            side = min(H, 1088)
            for x0 in sorted({0, (W - side) // 2, W - side}):
                runs.append((f[:side, x0:x0 + side], x0, 0, side))
        for img, ox, oy, size in runs:
            r = m.predict(img, imgsz=size, conf=.02, classes=cls, verbose=False, device="mps")[0]
            for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                found.append((tag, ox + (b[0] + b[2]) / 2, oy + (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]), c))
    cands = []
    for tag, x, y, s, c in sorted(found, key=lambda t: -t[4]):
        hit = next((d for d in cands if abs(d["x"] - x) < 12 and abs(d["y"] - y) < 12), None)
        if hit is None:
            hit = {"x": round(x, 1), "y": round(y, 1), "size": round(s, 1), "scores": {}}; cands.append(hit)
        hit["scores"][tag] = max(hit["scores"].get(tag, 0), round(c, 3))
    return sorted(cands, key=lambda d: -max(d["scores"].values()))[:12]
frames = {}
rng = random.Random(11)
for clip, (mid, n, group) in VIDEOS.items():
    job = db.execute("SELECT id FROM jobs WHERE match_id=? AND status='completed' ORDER BY created_at DESC LIMIT 1", (mid,)).fetchone()[0]
    rows = db.execute("SELECT frame_number, time_seconds FROM analysis_frames WHERE job_id=? AND play_state='live' ORDER BY frame_number", (job,)).fetchall()
    taken = [v["time"] for v in old.values() if v["clip"] == clip]
    picked = []
    for fn, t in rng.sample(rows, len(rows)):
        if all(abs(t - p) >= 8 for p in taken + [q[1] for q in picked]): picked.append((fn, t))
        if len(picked) == n: break
    cap = cv2.VideoCapture(str(ROOT / f"data/product.nosync/matches/{mid}/upload.mp4"))
    for fn, t in sorted(picked):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn); ok, f = cap.read()
        key = f"{clip}_{fn}"; cv2.imwrite(str(out / f"{key}.png"), f)
        cands = predict(f)
        frames[key] = {"clip": clip, "match_id": mid, "group": group, "frame": fn, "time": t, "image": f"{key}.png",
                       "size": [f.shape[1], f.shape[0]], "candidates": cands}
        s = 960 / f.shape[1]; vis = cv2.resize(f, (960, round(f.shape[0] * s)))
        for i, d in enumerate(cands):
            cx, cy = round(d["x"] * s), round(d["y"] * s)
            cv2.circle(vis, (cx, cy), 11, (0, 255, 255), 1); cv2.putText(vis, str(i), (cx + 9, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 255), 2)
        crops = []
        for i, d in enumerate(cands):
            r = max(20, round(d["size"] * 2.5)); x, y = round(d["x"]), round(d["y"])
            pad = cv2.copyMakeBorder(f, r, r, r, r, cv2.BORDER_CONSTANT)
            c = cv2.resize(pad[y:y + 2 * r, x:x + 2 * r], (120, 120), interpolation=cv2.INTER_NEAREST)
            cv2.circle(c, (60, 60), 24, (0, 255, 255), 1)
            best = max(d["scores"].items(), key=lambda kv: kv[1])
            tile = np.zeros((138, 120, 3), np.uint8); tile[:120] = c
            cv2.putText(tile, f"{i} {best[0]} {best[1]:.2f}", (2, 133), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 255, 255), 1); crops.append(tile)
        while len(crops) < 16: crops.append(np.zeros((138, 120, 3), np.uint8))
        grid = np.vstack([np.hstack(crops[:8]), np.hstack(crops[8:16])])
        sheet = np.vstack([vis, cv2.resize(grid, (960, round(grid.shape[0] * 960 / grid.shape[1])))])
        cv2.imwrite(str(out / f"{key}_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 82])
        print(key, round(t, 1), len(cands), flush=True)
json.dump(frames, open(out / "candidates.json", "w"), indent=1)
