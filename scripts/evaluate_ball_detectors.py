"""Score ball detectors on hand-labelled broadcast frames.

usage: evaluate_ball_detectors.py REFERENCE_DIR [--json-out FILE]

REFERENCE_DIR holds candidates.json (frames and proposed ball locations) and labels.json
(the true ball per frame, or null when no ball is visible). A prediction is correct when its
centre lies within max(12 px, 0.6 x ball size) of the labelled ball.
"""
import argparse, json, math, time
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"football_v5": (ROOT / "models/detector/best.pt", [0]),
          "soccernet_broadcast": (ROOT / "models/detector_snmot_ball/best.pt", [1]),
          "generic_coco": (ROOT / "yolo11n.pt", [32])}
CONFIGS = [("football_v5", 800, False), ("football_v5", 1280, False), ("football_v5", 1920, False),
           ("football_v5", 800, True),
           ("soccernet_broadcast", 960, False), ("soccernet_broadcast", 1280, False), ("soccernet_broadcast", 1920, False),
           ("soccernet_broadcast", 960, True),
           ("generic_coco", 1280, False), ("generic_coco", 1920, False), ("generic_coco", 640, True)]
THRESHOLDS = (.05, .12, .25, .4)


def tiles(width: int, height: int, overlap: float = .15):
    """2 x 2 grid with overlap, so a ball on a seam is whole in one tile."""
    tw, th = round(width / (2 - overlap)), round(height / (2 - overlap))
    return [(x, y, x + tw, y + th) for x in (0, width - tw) for y in (0, height - th)]


def predict(model, classes, frame, size, tiled):
    if not tiled:
        r = model.predict(frame, imgsz=size, conf=.01, classes=classes, verbose=False)[0]
        return [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]), c)
                for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    out = []
    for x1, y1, x2, y2 in tiles(frame.shape[1], frame.shape[0]):
        for x, y, s, c in predict(model, classes, frame[y1:y2, x1:x2], size, False):
            if all(math.hypot(x + x1 - o[0], y + y1 - o[1]) > 8 for o in out):
                out.append((x + x1, y + y1, s, c))
            else:
                hit = min(out, key=lambda o: math.hypot(x + x1 - o[0], y + y1 - o[1]))
                if c > hit[3]:
                    out[out.index(hit)] = (x + x1, y + y1, s, c)
    return out


def truth(frame: dict, label: dict):
    ball = label["ball"]
    if ball is None:
        return None
    if isinstance(ball, int):
        c = frame["candidates"][ball]
        return c["x"], c["y"], c["size"]
    return ball["x"], ball["y"], ball["size"]


def near(point, target) -> bool:
    return math.hypot(point[0] - target[0], point[1] - target[1]) <= max(12, .6 * target[2])


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("reference", type=Path); parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    frames = json.load(open(args.reference / "candidates.json"))
    labels = {k: v for k, v in json.load(open(args.reference / "labels.json")).items() if not k.startswith("_") and v != "unclear"}
    images = {k: cv2.imread(str(args.reference / frames[k]["image"])) for k in labels}
    loaded = {name: YOLO(str(path)) for name, (path, _) in MODELS.items()}
    results = {}
    for name, size, tiled in CONFIGS:
        tag = f"{name}@{size}{'x4tiles' if tiled else ''}"
        preds, started = {}, time.perf_counter()
        for key, image in images.items():
            preds[key] = predict(loaded[name], MODELS[name][1], image, size, tiled)
        ms = (time.perf_counter() - started) / len(images) * 1000
        results[tag] = {"ms_per_frame": round(ms, 1), "predictions": {k: [[round(v, 3) for v in p] for p in ps] for k, ps in preds.items()}}
    summary = score(results, frames, labels)
    for tag, row in summary.items():
        print(f"{tag:34s} {row['ms_per_frame']:6.1f} ms  " + "  ".join(
            f"t{t}: rec {row[str(t)]['recall']:.2f} top1 {row[str(t)]['top1']:.2f} fp/frame {row[str(t)]['fp_per_frame']:.2f}" for t in THRESHOLDS))
    if args.json_out:
        json.dump({"summary": summary, "raw": results}, open(args.json_out, "w"))


def score(results, frames, labels, thresholds=THRESHOLDS):
    visible = [k for k, v in labels.items() if v["ball"] is not None]
    summary = {}
    for tag, res in results.items():
        row = {"ms_per_frame": res["ms_per_frame"], "visible_frames": len(visible), "frames": len(labels)}
        for t in thresholds:
            hits = top = fp = 0
            for key, label in labels.items():
                target = truth(frames[key], label)
                ignore = [(frames[key]["candidates"][i]["x"], frames[key]["candidates"][i]["y"], max(12, frames[key]["candidates"][i]["size"]))
                          for i in label.get("ignore", [])]
                kept = [p for p in res["predictions"][key] if p[3] >= t]
                good = [p for p in kept if target and near(p, target)]
                fp += sum(1 for p in kept if p not in good and not any(near(p, i) for i in ignore))
                if target:
                    hits += bool(good)
                    top += bool(kept) and near(max(kept, key=lambda p: p[3]), target)
            row[str(t)] = {"recall": hits / len(visible), "top1": top / len(visible), "fp_per_frame": fp / len(labels)}
        summary[tag] = row
    return summary


if __name__ == "__main__":
    main()
