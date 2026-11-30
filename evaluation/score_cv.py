"""Small-window SoccerNet detection and application tracking benchmark."""
from __future__ import annotations

import argparse
from collections import Counter
import configparser
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

PROTOCOL = json.loads(Path(__file__).with_name("cv_benchmark.json").read_text())
PERSON = {"person", "red_team", "white_team", "player", "goalkeeper", "goalkeepers"}
BALL = {"ball", "sports ball"}


def reference(folder, pick):
    info = configparser.ConfigParser()
    info.read(folder / "gameinfo.ini")
    assert int(info["Sequence"]["gameID"]) == pick["match"]
    roles = {int(key.split("_")[1]): role.split(";")[0].strip()
             for key, role in info["Sequence"].items() if key.startswith("trackletid_")}
    frames = {i: [] for i in range(pick["first"], pick["stop"], PROTOCOL["stride"])}
    for record in np.loadtxt(folder / "gt.txt", delimiter=","):
        frame, identity, x, y, w, h = record[:6]
        if int(frame) not in frames:
            continue
        role = roles[int(identity)]
        entity = "ball" if role == "ball" else "player" if role.startswith(("player", "goalkeeper")) else "other"
        team = "A" if role.endswith(" left") else "B" if role.endswith(" right") else None
        frames[int(frame)].append({"box": [x, y, x+w, y+h], "type": entity, "id": int(identity), "team": team})
    return frames


def iou(guess, truth):
    a, b = np.asarray(guess), np.asarray(truth)
    edges = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]))
    area = np.prod(edges, axis=-1)
    return area / np.maximum(1e-9, np.prod(a[..., 2:] - a[..., :2], axis=-1)
                             + np.prod(b[..., 2:] - b[..., :2], axis=-1) - area)


def spatial_pairs(guesses, truths, threshold=.5):
    if not guesses or not truths:
        return []
    overlap = iou(np.array([item["box"] for item in guesses])[:, None, :], [item["box"] for item in truths])
    left, right = linear_sum_assignment(np.where(overlap >= threshold, -100.0-overlap, 0.0))
    return [(i, j) for i, j in zip(left, right) if overlap[i, j] >= threshold]


def centers(rows):
    return np.array([(np.array(row["box"][:2])+row["box"][2:])/2 for row in rows])


def ranking_ap(truths, guesses, threshold):
    ranked = sorted(((frame, row) for frame, rows in guesses.items() for row in rows),
                    key=lambda pair: -pair[1]["confidence"])
    total = sum(map(len, truths.values()))
    if not total:
        return None
    used = set()
    hits = []
    for frame, row in ranked:
        valid = [index for index in range(len(truths[frame])) if (frame, index) not in used]
        scores = iou(row["box"], [truths[frame][j]["box"] for j in valid]) if valid else []
        match = len(scores) and max(scores) >= threshold
        hits.append(bool(match))
        if match:
            used.add((frame, valid[int(np.argmax(scores))]))
    if not hits:
        return 0.0
    recall = np.cumsum(hits) / total
    precision = np.cumsum(hits) / np.arange(1, len(hits)+1)
    return float(np.mean([np.max(precision[recall >= r], initial=0) for r in np.linspace(0, 1, 101)]))


def detection(truths, guesses, kind):
    truths = {frame: [item for item in rows if item["type"] == kind] for frame, rows in truths.items()}
    guesses = {frame: [item for item in rows if item["type"] == kind] for frame, rows in guesses.items()}
    threshold = PROTOCOL["player_confidence" if kind == "player" else "ball_confidence"]
    tp = fp = fn = 0
    errors = []
    for frame, gt in truths.items():
        pred = [item for item in guesses[frame] if item["confidence"] >= threshold]
        if kind == "ball":
            distance = np.linalg.norm(centers(pred)[:, None, :] - centers(gt)[None, :, :], axis=2) if pred and gt else None
            matches = []
            if distance is not None:
                cutoff = PROTOCOL["ball_center_tolerance_px"]
                left, right = linear_sum_assignment(np.where(distance <= cutoff, distance, 1e6))
                matches = [(i, j) for i, j in zip(left, right) if distance[i, j] <= cutoff]
                errors.extend(float(distance[i, j]) for i, j in matches)
        else:
            matches = spatial_pairs(pred, gt)
        tp += len(matches)
        fp += len(pred) - len(matches)
        fn += len(gt) - len(matches)
    aps = [ranking_ap(truths, guesses, n) for n in np.arange(.5, 1, .05)]
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp+fp) if tp+fp else None,
            "recall": tp / (tp+fn) if tp+fn else None, "ap50": aps[0],
            "map50_95": float(np.mean(aps)) if aps[0] is not None else None,
            **({"mean_center_error_px": float(np.mean(errors)) if errors else None} if kind == "ball" else {})}


def benchmark_detection(root, weights, device, tile=False):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    all_truth, all_guess, per_excerpt = {}, {}, {}
    for label, pick in PROTOCOL["excerpts"].items():
        folder = root / f"SNMOT-{label}"
        gt = reference(folder, pick)
        predictions = {}
        start = time.monotonic()
        for index in gt:
            frame = cv2.imread(str(folder / f"{index:06}.jpg"))
            h, w = frame.shape[:2]
            crops = [(frame, 0, 0)]
            if tile:
                mw, mh = round(w*.63), round(h*.63)
                crops += [(frame[y:y+mh, x:x+mw], x, y) for y in (0, h-mh) for x in (0, w-mw)]
            guesses = []
            for image, dx, dy in crops:
                result = model.predict(image, conf=.05, imgsz=PROTOCOL["image_size"], device=device, verbose=False)[0]
                for box in result.boxes.data.cpu().numpy():
                    x, y, x2, y2, confidence, cls = map(float, box)
                    name = model.names[int(cls)].lower()
                    kind = "player" if name in PERSON else "ball" if name in BALL else None
                    if kind and (not (dx or dy or image is not frame) or kind == "ball"):
                        guesses.append({"box": [x+dx, y+dy, x2+dx, y2+dy], "confidence": confidence, "type": kind})
            retained = []
            for item in sorted(guesses, key=lambda row: -row["confidence"]):
                if not tile or item["type"] != "ball" or not any(row["type"] == "ball" and iou(item["box"], row["box"]) > .35 for row in retained):
                    retained.append(item)
            predictions[index] = retained
        per_excerpt[label] = {"seconds": time.monotonic()-start, **{k: detection(gt, predictions, k) for k in ("player", "ball")}}
        all_truth.update({(label, key): val for key, val in gt.items()})
        all_guess.update({(label, key): val for key, val in predictions.items()})
    return {"weights": str(weights), "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "device": device, "ball_tiles": tile, "per_excerpt": per_excerpt,
            **{k: detection(all_truth, all_guess, k) for k in ("player", "ball")}}


def tracking(ground_truth, outputs):
    associations, last, matrix = Counter(), {}, Counter()
    gt_count = pred_count = switches = 0
    for frame, truths in ground_truth.items():
        people = [item for item in truths if item["type"] == "player"]
        predicted = outputs[frame]
        gt_count += len(people)
        pred_count += len(predicted)
        if predicted and people:
            overlap = iou(np.array([item["box"] for item in predicted])[:, None, :], [item["box"] for item in people])
            for i, j in zip(*np.where(overlap >= .5)):
                associations[people[j]["id"], predicted[i]["track_id"]] += 1
        for i, j in spatial_pairs(predicted, people):
            pred, gt = predicted[i], people[j]
            if gt["id"] in last and last[gt["id"]] != pred["track_id"]:
                switches += 1
            last[gt["id"]] = pred["track_id"]
            if gt["team"] is not None:
                matrix[f'{gt["team"]}->{pred.get("team") or "UNKNOWN"}'] += 1
    left = sorted({candidate[0] for candidate in associations})
    right = sorted({candidate[1] for candidate in associations})
    overlap = np.array([[associations[a, b] for b in right] for a in left])
    idtp = int(overlap[linear_sum_assignment(-overlap)].sum()) if overlap.size else 0
    matched = sum(matrix.values())
    correct = matrix["A->A"] + matrix["B->B"]
    return {"idf1": 2*idtp/(gt_count+pred_count) if gt_count+pred_count else None, "id_switches": switches,
            "identity_matches": idtp, "gt_rows": gt_count, "prediction_rows": pred_count,
            "team_confusion": dict(matrix), "team_accuracy_including_abstentions": correct/matched if matched else None}


def score_application(root, reports, label):
    excerpts = []
    aggregate_confusion = Counter()
    for seq, pick in PROTOCOL["excerpts"].items():
        report = json.loads((reports / f"{seq}-{label}-report.json").read_text())
        gt = reference(root / f"SNMOT-{seq}", pick)
        frames = {row["frame_number"] + pick["first"]: row for row in report["frames"]}
        if frames.keys() != gt.keys():
            raise ValueError("The sampled source frames differ from the frozen reference")
        result = tracking(gt, {i: frames[i]["players"] for i in gt})
        aggregate_confusion.update(result["team_confusion"])
        scores, balls, observed = [], 0, 0
        for index, entities in gt.items():
            matches = centers([entity for entity in entities if entity["type"] == "ball"])
            balls += bool(len(matches))
            guess = frames[index]
            if guess["ball_status"] != "observed":
                continue
            observed += 1
            error = min((np.hypot(x-guess["ball_x"], y-guess["ball_y"]) for x, y in matches), default=np.inf)
            if error <= PROTOCOL["ball_center_tolerance_px"]:
                scores.append(float(error))
        shots = report["shot_candidates"]
        distances = [abs(pick["event_seconds"] - candidate["start"]) for candidate in shots]
        has_shot = pick["action"].startswith("Shots")
        match = has_shot and bool(distances) and min(distances) <= PROTOCOL["shot_tolerance_seconds"]
        excerpts.append({
            "seq": seq, "job": report["analysis_run"]["id"], "wall_seconds": report["wall_seconds"],
            "ball_correct": len(scores), "ball_observed": observed, "ball_reference": balls,
            "mean_center_error_px": float(np.mean(scores)) if scores else None, "tracking": result,
            "unknown_frames": sum(row["original_possession"] == "unknown" for row in frames.values()),
            "frame_count": len(gt), "shot_cues": len(shots), "shot_true_positive": int(match),
            "shot_annotated": int(has_shot), "shot_timestamp_error_seconds": min(distances) if match else None,
        })
    totals = {key: sum(clip[key] for clip in excerpts) for key in
              ("ball_correct", "ball_observed", "ball_reference", "unknown_frames", "frame_count",
               "shot_cues", "shot_true_positive", "shot_annotated")}
    tracks = [clip["tracking"] for clip in excerpts]
    totals.update(
        idf1=2*sum(row["identity_matches"] for row in tracks)/sum(row["gt_rows"] + row["prediction_rows"] for row in tracks),
        id_switches=sum(row["id_switches"] for row in tracks),
        team_confusion=dict(aggregate_confusion),
        team_accuracy_including_abstentions=(aggregate_confusion["A->A"] + aggregate_confusion["B->B"])/sum(aggregate_confusion.values()) if aggregate_confusion else None,
    )
    return {"per_excerpt": excerpts, "totals": totals}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path)
    source.add_argument("--reports", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--tiles", action="store_true")
    args = parser.parse_args()
    if args.reports:
        if not args.label:
            parser.error("--reports requires the file label")
        scores = score_application(args.root, args.reports, args.label)
    else:
        scores = benchmark_detection(args.root, args.weights, args.device, args.tiles)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
