"""Run real YOLO inference, tracking, jersey grouping, and cautious possession estimates."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .config import load_config
from .possession import Ball, Player, PossessionEstimator
from .team import classify_jersey, jersey_hsv


def analyze_video(source: str | Path, output_dir: str | Path, config_path: str | Path | None = None) -> dict:
    from ultralytics import YOLO

    cfg = load_config(config_path) if config_path else load_config()
    source, output_dir = Path(source), Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(source)
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise ValueError("Video FPS metadata is missing")
    max_frames = int(fps * cfg["video"]["max_seconds"])
    stride = cfg["video"]["frame_stride"]
    model = YOLO(cfg["detector"]["weights"])
    names = {int(k): str(v).lower() for k, v in model.names.items()}
    is_football_model = {"ball", "red_team", "white_team"}.issubset(set(names.values()))
    if not is_football_model and not {"person", "sports ball"}.issubset(set(names.values())):
        raise ValueError("Detector needs Ball/Red_Team/White_Team or COCO person/sports ball classes")
    estimator = PossessionEstimator(cfg["possession"]["max_ball_player_distance_fraction"],
                                     cfg["possession"]["confirmation_frames"],
                                     cfg["possession"]["missing_ball_grace_frames"])
    # A/B are arbitrary color groups. Without labeled team exemplars, officials may enter a group.
    prototypes: dict[str, np.ndarray] = {}
    observed_colors: list[np.ndarray] = []
    rows = []
    writer = None
    frame_index = -1
    try:
        while frame_index + 1 < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % stride:
                continue
            h, w = frame.shape[:2]
            if w > cfg["video"]["max_width"]:
                scale = cfg["video"]["max_width"] / w
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)))
                h, w = frame.shape[:2]
            result = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False,
                                 conf=cfg["detector"]["confidence"], iou=cfg["detector"]["iou"],
                                 imgsz=cfg["detector"]["image_size"])[0]
            people = []
            balls = []
            boxes = result.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    class_id = int(boxes.cls[i].item())
                    label = names.get(class_id, "")
                    if label not in ("person", "sports ball", "ball", "red_team", "white_team"):
                        continue
                    x1, y1, x2, y2 = map(int, boxes.xyxy[i].tolist())
                    confidence = float(boxes.conf[i].item())
                    track_id = int(boxes.id[i].item()) if boxes.id is not None else -1
                    if label in ("sports ball", "ball"):
                        balls.append((confidence, Ball((x1+x2)/2, (y1+y2)/2), (x1,y1,x2,y2)))
                    else:
                        color = jersey_hsv(frame, (x1,y1,x2,y2), cfg["team"]["minimum_saturation"])
                        if not is_football_model and color is not None and len(observed_colors) < 150:
                            observed_colors.append(color)
                        learned_team = "A" if label == "red_team" else "B" if label == "white_team" else None
                        people.append((track_id, (x1,y1,x2,y2), color, confidence, learned_team))
            if not prototypes and len(observed_colors) >= 20:
                # k-means gives candidate jersey groups, never verified team identities.
                samples = np.float32(observed_colors)
                _, _, centers = cv2.kmeans(samples, 2, None,
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.2), 5,
                    cv2.KMEANS_PP_CENTERS)
                prototypes = {"A": centers[0], "B": centers[1]}
            players = []
            for track_id, box, color, confidence, learned_team in people:
                team = learned_team if is_football_model else classify_jersey(color, prototypes, cfg["team"]["minimum_color_distance"])
                players.append(Player(track_id, team, (box[0]+box[2])/2, box[3]))
                cv2.rectangle(frame, box[:2], box[2:], (0, 230, 180) if team == "A" else (230, 120, 40), 2)
                cv2.putText(frame, f"{team or '?'} #{track_id}", (box[0], max(18,box[1]-5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
            ball = max(balls, key=lambda x:x[0])[1] if balls else None
            if balls:
                cv2.rectangle(frame, max(balls,key=lambda x:x[0])[2][:2],
                              max(balls,key=lambda x:x[0])[2][2:], (0,255,255), 2)
            estimate = estimator.update(ball, players, w, h)
            cv2.putText(frame, f"Possession: {estimate['team']} ({estimate['reason']})", (20,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 4)
            cv2.putText(frame, f"Possession: {estimate['team']} ({estimate['reason']})", (20,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
            if writer is None:
                writer = cv2.VideoWriter(str(output_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps / stride, (w,h))
                if not writer.isOpened():
                    raise RuntimeError("Cannot create annotated video")
            writer.write(frame)
            rows.append({"frame": frame_index, "time_seconds": round(frame_index/fps, 3),
                         "people_detected": len(people), "ball_detected": bool(ball),
                         "possession": estimate["team"], "reason": estimate["reason"],
                         "nearest_track_id": estimate["nearest_track_id"],
                         "distance_pixels": estimate["distance_pixels"]})
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if not rows:
        raise ValueError("No frames were processed")
    import csv
    with (output_dir / "timeline.csv").open("w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    counts = estimator.counts
    summary = {"source": str(source), "frames_processed": len(rows), "fps": fps,
               "sampled_duration_seconds": len(rows)*stride/fps,
               "detector_weights": cfg["detector"]["weights"],
               "team_labels": "model red/white classes, unverified on this video" if is_football_model else "unverified color clusters A/B",
               "possession_frame_counts": counts,
               "possession_share_all_frames": {k:v/len(rows) for k,v in counts.items()},
               "ball_detection_rate_on_sampled_frames": sum(r["ball_detected"] for r in rows)/len(rows),
               "limitations": ["Small ball may be missed", "A/B team identities are not verified against this video",
                               "broadcast camera motion and occlusion can break tracking",
                               "distance heuristic is not ground-truth possession"]}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--output", default="outputs/latest")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    print(json.dumps(analyze_video(args.video, args.output, args.config), indent=2))


if __name__ == "__main__":
    main()

