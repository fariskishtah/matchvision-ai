"""Replay the ball tracker over the seconds before each labelled frame and score what it reports there.

usage: evaluate_ball_tracking.py REFERENCE_DIR CLIPS_DIR [--seconds 4] [--json-out FILE]

Each configuration feeds per-sample detector candidates into BallMemory exactly as an analysis
does (stride 2, reset on hard cuts and non-play views) and records the tracker's ball at the
labelled frame: correct, wrong place, or none.
"""
import argparse, json, math, pickle
from pathlib import Path

import cv2
from ultralytics import YOLO

from matchvision.product.analysis import NON_PLAY_PITCH, BallMemory, is_hard_cut, pitch_fraction, scene_signature

ROOT = Path(__file__).resolve().parents[1]
DETECTORS = {"v5_1280": (ROOT / "models/detector/best.pt", [0], 1280),
             "sn_1280": (ROOT / "models/detector_snmot_ball/best.pt", [1], 1280),
             "coco_800": (ROOT / "yolo11n.pt", [32], 800)}
CONFIGS = {"current: v5@1280": ["v5_1280"], "sn@1280": ["sn_1280"], "sn@1280 + coco@800": ["sn_1280", "coco_800"],
           "v5@1280 + coco@800": ["v5_1280", "coco_800"]}


def near(x, y, target) -> bool:
    return math.hypot(x - target[0], y - target[1]) <= max(12, .6 * target[2])


def merged(sources: list[list[dict]]) -> list[dict]:
    out: list[dict] = []
    for items in sources:
        for item in items:
            hit = next((o for o in out if abs(o["x"] - item["x"]) < 12 and abs(o["y"] - item["y"]) < 12), None)
            if hit is None:
                out.append(dict(item))
            elif item["confidence"] > hit["confidence"]:
                hit.update(item)
    return out


VARIANTS = {"rule .75/.35": (.75, .35), "rule .5/.25": (.5, .25), "rule .4/.2": (.4, .2), "rule .3/.15": (.3, .15)}


def sample_detections(args, info, models):
    if not models:
        models.update({name: YOLO(str(path)) for name, (path, _, _) in DETECTORS.items()})
    cap = cv2.VideoCapture(str(args.clips / info["video"])); fps = cap.get(cv2.CAP_PROP_FPS)
    start = max(0, info["frame"] - round(args.seconds * fps)); start -= (info["frame"] - start) % args.stride
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    samples = []
    for number in range(start, info["frame"] + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if (number - start) % args.stride:
            continue
        detections = {}
        for name, (_, classes, size) in DETECTORS.items():
            r = models[name].predict(frame, imgsz=size, conf=.05, classes=classes, verbose=False)[0]
            detections[name] = [{"x": (b[0] + b[2]) / 2, "y": (b[1] + b[3]) / 2, "confidence": c, "box": tuple(b)}
                                for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        samples.append((number, scene_signature(frame), pitch_fraction(frame) >= NON_PLAY_PITCH, detections, frame.shape))
    return [(n, sig, live, det, shape) for n, sig, live, det, shape in samples]


def run_configs(key, samples, target, outcome, floors):
    for config, sources in CONFIGS.items():
        for variant, (single, pair) in VARIANTS.items():
            for floor in floors:
                memory, previous, result = BallMemory(3, single, pair), None, None
                for index, (number, signature, live, detections, shape) in enumerate(samples):
                    if (previous is not None and is_hard_cut(previous, signature)) or not live:
                        memory = BallMemory(3, single, pair)
                    previous = signature
                    candidates = [c for c in merged([detections[s] for s in sources]) if c["confidence"] >= floor]
                    result = memory.update(index, candidates, shape[1], shape[0], config) if live else {"status": "unknown"}
                if result["status"] in ("observed", "predicted"):
                    verdict = "correct" if target and near(result["x"], result["y"], target) else "wrong_place"
                else:
                    verdict = "missed" if target else "correct_none"
                outcome.setdefault(f"{config} | {variant} | floor {floor}", {})[key] = {
                    "verdict": verdict, "status": result["status"], "reason": result.get("rejection_reason")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path); parser.add_argument("clips", type=Path)
    parser.add_argument("--seconds", type=float, default=4.0); parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--cache", type=Path, help="detections are stored here and reused on later runs")
    args = parser.parse_args()
    cache = pickle.load(open(args.cache, "rb")) if args.cache and args.cache.exists() else {}
    frames = json.load(open(args.reference / "candidates.json"))
    labels = {k: v for k, v in json.load(open(args.reference / "labels.json")).items() if not k.startswith("_") and v != "unclear"}
    models = {}
    floors = (.05, .12)
    outcome: dict = {}
    for key, label in labels.items():
        info = frames[key]
        ball = label["ball"]
        target = None if ball is None else ((info["candidates"][ball]["x"], info["candidates"][ball]["y"], info["candidates"][ball]["size"])
                                            if isinstance(ball, int) else (ball["x"], ball["y"], ball["size"]))
        if key in cache:
            samples = cache[key]
        else:
            samples = sample_detections(args, info, models)
            cache[key] = samples
        run_configs(key, samples, target, outcome, floors)
        print(key, "done", flush=True)
    if args.cache:
        pickle.dump(cache, open(args.cache, "wb"))
    visible = [k for k, v in labels.items() if v["ball"] is not None]
    print()
    for tag, rows in outcome.items():
        correct = sum(rows[k]["verdict"] == "correct" for k in visible)
        wrong = sum(r["verdict"] == "wrong_place" for r in rows.values())
        print(f"{tag:58s} ball right {correct}/{len(visible)}  wrong place {wrong}/{len(rows)}  "
              f"rejected-while-reacquiring {sum(rows[k]['reason'] == 'awaiting_reacquisition_evidence' for k in visible)}")
    if args.json_out:
        json.dump(outcome, open(args.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
