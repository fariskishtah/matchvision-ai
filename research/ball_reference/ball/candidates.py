"""Pick random live frames per clip, collect ball candidates from several detectors, draw contact sheets for manual labelling."""
import json, random, sqlite3, sys, cv2, numpy as np
from pathlib import Path
from ultralytics import YOLO
C = Path.home() / "Developer/matchvision-media/clips"
CLIPS = {"laliga": ("spanish-laliga-real-betis-valencia-cf-2018-03-18.mp4", "4e01bff0aa65414f94c44eb99d43e192"),
         "egypt": ("egyptian-republic-league-u-born-2006-egyptian-premier-league-substitute-al-ahly-zamalek-20.mp4", "d6d7ae6443964b1dbf263ce8c19b8800"),
         "ucl": ("uefa-champions-league-valencia-cf-leeds-united-2001-05-08.mp4", "3fc41faf08034fe98713eac3d41d6508"),
         "caf": ("caf-champions-league-al-ahly-sonidep-2020-12.mp4", "84cefc4ca15147a8878b39946c69c379"),
         "efl": ("english-football-league-premier-league-substitute-highlights-only-luton-town-bradford-city.mp4", "6d1a0c0043054f169ea6756da15c1728")}
PER_CLIP = 12
out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
db = sqlite3.connect("file:data/product.nosync/matchvision.sqlite3?mode=ro", uri=True)
models = {"v5": YOLO("models/detector/best.pt"), "sn": YOLO("models/detector_snmot_ball/best.pt"),
          "snp": YOLO("models/detector_snmot_pilot/best.pt"), "coco": YOLO("yolo11n.pt")}
BALL = {"v5": [0], "sn": [1], "snp": [1], "coco": [32]}
CONFIGS = [("v5", 1280), ("v5", 1920), ("sn", 1280), ("sn", 1920), ("snp", 1280), ("coco", 1280), ("coco", 1920)]
frames = {}
rng = random.Random(7)
for clip, (name, job) in CLIPS.items():
    rows = db.execute("SELECT frame_number, time_seconds FROM analysis_frames WHERE job_id=? AND play_state='live' ORDER BY frame_number", (job,)).fetchall()
    picked = []
    for fn, t in rng.sample(rows, len(rows)):
        if all(abs(t - p[1]) >= 15 for p in picked): picked.append((fn, t))
        if len(picked) == PER_CLIP: break
    cap = cv2.VideoCapture(str(C / name))
    for fn, t in sorted(picked):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn); ok, f = cap.read()
        key = f"{clip}_{fn}"; cv2.imwrite(str(out / f"{key}.png"), f)
        cands = []
        for m, size in CONFIGS:
            r = models[m].predict(f, imgsz=size, conf=.01, classes=BALL[m], verbose=False, device="mps")[0]
            for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                hit = next((d for d in cands if abs(d["x"] - x) < 12 and abs(d["y"] - y) < 12), None)
                if hit is None:
                    hit = {"x": round(x, 1), "y": round(y, 1), "size": round(max(b[2]-b[0], b[3]-b[1]), 1), "scores": {}}; cands.append(hit)
                tag = f"{m}{size}"; hit["scores"][tag] = max(hit["scores"].get(tag, 0), round(c, 3))
        cands.sort(key=lambda d: -max(d["scores"].values()))
        cands = cands[:16]
        frames[key] = {"clip": clip, "frame": fn, "time": t, "image": f"{key}.png", "size": [f.shape[1], f.shape[0]], "candidates": cands}
        # sheet: full frame with numbered circles + zoomed crops
        s = 1280 / f.shape[1]; vis = cv2.resize(f, (1280, round(f.shape[0] * s)))
        for i, d in enumerate(cands):
            cx, cy = round(d["x"] * s), round(d["y"] * s)
            cv2.circle(vis, (cx, cy), 14, (0, 255, 255), 1); cv2.putText(vis, str(i), (cx + 12, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 2)
        crops = []
        for i, d in enumerate(cands):
            r = max(24, round(d["size"] * 2.5)); x, y = round(d["x"]), round(d["y"])
            pad = cv2.copyMakeBorder(f, r, r, r, r, cv2.BORDER_CONSTANT)
            c = cv2.resize(pad[y:y + 2 * r, x:x + 2 * r], (160, 160), interpolation=cv2.INTER_NEAREST)
            cv2.circle(c, (80, 80), 30, (0, 255, 255), 1)
            best = max(d["scores"].items(), key=lambda kv: kv[1])
            tile = np.zeros((190, 160, 3), np.uint8); tile[:160] = c
            cv2.putText(tile, f"{i} {best[0]} {best[1]:.2f} n{len(d['scores'])}", (3, 182), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1); crops.append(tile)
        while len(crops) < 16: crops.append(np.zeros((190, 160, 3), np.uint8))
        grid = np.vstack([np.hstack(crops[:8]), np.hstack(crops[8:16])])
        sheet = np.vstack([cv2.resize(vis, (1280, round(vis.shape[0] * 1280 / vis.shape[1]))), cv2.resize(grid, (1280, round(grid.shape[0] * 1280 / grid.shape[1])))])
        cv2.imwrite(str(out / f"{key}_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(key, round(t, 1), len(cands))
json.dump(frames, open(out / "candidates.json", "w"), indent=1)
