"""Replay the pipeline's ball tracker +-4 s around each hand-labelled frame, then gap-fill, and score the labelled frame.

Verdicts at the labelled frame: correct (within max(12px, .6 size)), wrong_place, missed (ball visible, none given),
correct_none / false_ball (no visible ball)."""
import json, math, pickle, sys
from pathlib import Path
import cv2
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from matchvision.product.analysis import NON_PLAY_PITCH, BallMemory, is_hard_cut, pitch_fraction, scene_signature, merge_ball_candidates
from matchvision.product.ball_fill import fill_ball_gaps
REF = Path.home() / "Developer/matchvision-media/reference/ball"
CLIPS = Path.home() / "Developer/matchvision-media/clips"
DET = {"sn": (ROOT / "models/detector_snmot_ball/best.pt", [1], 1280, 1.0),
       "coco_n": (ROOT / "yolo11n.pt", [32], 800, .7),
       "coco_m": (ROOT / "models/coco_medium/yolo11m.pt", [32], 1280, .7),
       "bv1": (ROOT / "models/ball_v1/ball_v1.pt", [0], 1280, 1.0)}
CONFIGS = {"sn+coco_m": ["sn", "coco_m"], "bv1+coco_m": ["bv1", "coco_m"], "bv1+sn+coco_m": ["bv1", "sn", "coco_m"], "bv1": ["bv1"]}
FILLS = [(2.0, 0.0)]
RULES = [(.6, .3)]
FLOORS = [.05, .12]
SECONDS, STRIDE = 4.0, 2
cache_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
cache = pickle.load(open(cache_path, "rb")) if cache_path and cache_path.exists() else {}
frames = json.load(open(REF / "candidates.json"))
labels = {k: v for k, v in json.load(open(REF / "labels.json")).items() if not k.startswith("_") and v != "unclear"}
models = {}

def near(x, y, t): return math.hypot(x - t[0], y - t[1]) <= max(12, .6 * t[2])

def samples_for(key, info):
    if key in cache and all(n in cache[key][0][4] for n in DET): return cache[key]
    have = cache.get(key)
    if not models: models.update({n: YOLO(str(p)) for n, (p, _, _, _) in DET.items()})
    cap = cv2.VideoCapture(str(CLIPS / info["video"])); fps = cap.get(cv2.CAP_PROP_FPS)
    span = round(SECONDS * fps); start = max(0, info["frame"] - span); start -= (info["frame"] - start) % STRIDE
    cap.set(cv2.CAP_PROP_POS_FRAMES, start); out = []
    for number in range(start, info["frame"] + span + 1):
        ok, frame = cap.read()
        if not ok: break
        if (number - start) % STRIDE: continue
        det = dict(have[len(out)][4]) if have else {}
        for n, (_, cls, size, weight) in DET.items():
            if n in det: continue
            r = models[n].predict(frame, imgsz=size, conf=.03, classes=cls, verbose=False, device="mps")[0]
            det[n] = [{"x": (b[0]+b[2])/2, "y": (b[1]+b[3])/2, "confidence": c * weight, "box": tuple(b), "source": n}
                      for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        out.append((number, number / fps, scene_signature(frame), pitch_fraction(frame) >= NON_PLAY_PITCH, det, frame.shape))
    cache[key] = out
    return out

result = {}
for key, label in labels.items():
    info = frames[key]; ball = label["ball"]
    target = None if ball is None else ((info["candidates"][ball]["x"], info["candidates"][ball]["y"], info["candidates"][ball]["size"])
                                        if isinstance(ball, int) else (ball["x"], ball["y"], ball["size"]))
    samples = samples_for(key, info)
    for (config, sources), rule, floor in [(cs, r, f) for cs in CONFIGS.items() for r in RULES for f in FLOORS]:
        config = f"{config} rule {rule} floor {floor}"; result.setdefault(config, {})
        memory, prev, rows = BallMemory(3, *rule), None, []
        for i, (number, t, sig, live, det, shape) in enumerate(samples):
            cut = prev is not None and is_hard_cut(prev, sig); prev = sig
            if cut or not live: memory = BallMemory(3, *rule)
            cands = [c for s in sources for c in det[s] if c["confidence"] >= floor]
            cands = merge_ball_candidates(cands, max(12.0, shape[1] * .006))
            b = memory.update(i, cands, shape[1], shape[0], "x") if live else {"status": "unknown"}
            rows.append({"frame": number, "time_seconds": t, "ball_status": b["status"], "ball_x": b.get("x"), "ball_y": b.get("y"),
                         "play_state": "live" if live else "non_play", "possession_reason": "camera_cut" if cut else None})
        idx = next(i for i, r in enumerate(rows) if r["frame"] >= info["frame"])
        stages = [("tracker", dict(rows[idx]))]
        for gap, hold in FILLS:
            copy = [dict(r) for r in rows]; fill_ball_gaps(copy, gap, hold); stages.append((f"fill {gap}s/{hold}s", copy[idx]))
        for stage, r in stages:
            has = r["ball_status"] in ("observed", "predicted", "estimated") and r["ball_x"] is not None
            v = ("correct" if near(r["ball_x"], r["ball_y"], target) else "close" if math.hypot(r["ball_x"]-target[0], r["ball_y"]-target[1]) <= 40 else "wrong_place") if (target and has) else \
                ("missed" if target else ("false_ball" if has else "correct_none"))
            result[config].setdefault(stage, {})[key] = v
    print(key, flush=True)
if cache_path: pickle.dump(cache, open(cache_path, "wb"))
visible = [k for k, v in labels.items() if v["ball"] is not None]
print()
for config, stages in result.items():
    for stage, rows in stages.items():
        cl = sum(rows[k] == "close" for k in visible); c = sum(rows[k] == "correct" for k in visible); w = sum(v == "wrong_place" for v in rows.values())
        m = sum(rows[k] == "missed" for k in visible); f = sum(v == "false_ball" for v in rows.values())
        print(f"{config:26s} {stage:13s} right {c}/{len(visible)} ({c/len(visible):.0%}) within 40px {c+cl}  wrong place {w}  missed {m}  ball shown with none visible {f}")
json.dump(result, open(str(Path(__file__).resolve().parent / "track_fill.json"), "w"), indent=1)
