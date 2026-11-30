"""Validated product settings and model registry."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "configs/product.yaml"
ANALYSIS_PROFILES = {
    "quick": {"image_size": 640, "max_width": 960, "frame_stride": 4},
    "standard": {},
    "high_detail": {"image_size": 1600, "max_width": 1920, "frame_stride": 2},
    "evidence_review": {"cv_evidence_mode": "temporal"},
    "review_first": {"image_size": 960, "max_width": 1280, "frame_stride": 1},
}

MODELS = {
    "football_v5": {
        "name": "Football detector v5", "purpose": "Ball and red/white player candidates",
        "path": ROOT / "models/detector/best.pt", "classes": ["Ball", "Red_Team", "White_Team"],
        "source": "Private Kaggle T4 run, corrected labels", "license": "Underlying video rights unresolved",
        "ball_recall_on_one_clip": 0.1935,
    },
    "football_v4": {
        "name": "Football detector v4", "purpose": "Comparison checkpoint only",
        "path": ROOT / "models/detector_pilot_v4/best.pt", "classes": ["Ball", "Red_Team", "White_Team"],
        "source": "Private Kaggle T4 run", "license": "Underlying video rights unresolved",
        "note": "12 test images skipped in original evaluation",
    },
    "soccernet_broadcast": {
        "name": "SoccerNet broadcast pilot", "purpose": "11-a-side broadcast players and tentative ball candidates",
        "path": ROOT / "models/detector_snmot_ball/best.pt", "classes": ["person", "ball", "referee"],
        "source": "Private Kaggle Tesla T4, SoccerNet Tracking 2023 research subset, version 2",
        "license": "Local research use; retain SoccerNet terms and base checkpoint license",
        "note": "Higher player recall on 3 held-out broadcasts. Ball recall remains low and depends on the view.",
    },
    "generic_coco": {
        "name": "Generic COCO baseline", "purpose": "Person and sports-ball baseline",
        "path": ROOT / "yolo11n.pt", "classes": ["person", "sports ball"],
        "source": "Ultralytics pretrained YOLO11n", "license": "AGPL-3.0",
    },
}


def validate_analysis(analysis: dict) -> None:
    bounds = {"image_size": (320, 1600), "max_width": (640, 3840), "frame_stride": (1, 30),
              "player_confidence": (0.01, 0.99), "ball_confidence": (0.01, 0.99),
              "ball_association_confidence": (0.01, 0.99), "max_seconds": (1, 14400),
              "possession_distance_fraction": (0.005, 0.3), "confirmation_frames": (1, 30),
              "missing_ball_grace_frames": (0, 30), "team_color_distance": (1, 150)}
    for key, (minimum, maximum) in bounds.items():
        value = analysis[key]
        if not isinstance(value, (int, float)) or not minimum <= value <= maximum:
            raise ValueError(f"analysis.{key} must be in [{minimum}, {maximum}]")
    if analysis["model"] not in MODELS:
        raise ValueError("Unknown model")


def load_settings() -> dict:
    data = yaml.safe_load(CONFIG_PATH.read_text())
    validate_analysis(data["analysis"])
    if data["resources"]["max_workers"] != 1:
        raise ValueError("This 8 GB profile supports one inference worker")
    return data


def model_status() -> list[dict]:
    return [{**{k: v for k, v in model.items() if k != "path"},
             "id": name, "ready": model["path"].is_file()}
            for name, model in MODELS.items()]
