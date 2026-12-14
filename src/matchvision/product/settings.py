"""Validated product settings and model registry."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "configs/product.yaml"
ANALYSIS_PROFILES = {
    "quick": {"image_size": 640, "player_image_size": 640, "max_width": 960, "frame_stride": 4},
    "standard": {},
    "distant_ball": {"distant_ball_recovery": True},
    "high_detail": {"image_size": 1600, "max_width": 1920, "frame_stride": 2},
    "shot_review": {"image_size": 1600, "max_width": 1920, "frame_stride": 1},
    "evidence_review": {"cv_evidence_mode": "temporal"},
    "review_first": {"image_size": 960, "max_width": 1280, "frame_stride": 1},
}

MODELS = {
    "football_v5": {
        "name": "Football detector v5", "purpose": "Ball and red/white player candidates; used by the overhead camera mode",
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
        "name": "SoccerNet broadcast pilot", "purpose": "Default broadcast ball detector (1280 px); also 11-a-side players",
        "path": ROOT / "models/detector_snmot_ball/best.pt", "classes": ["person", "ball", "referee"],
        "source": "Private Kaggle Tesla T4, SoccerNet Tracking 2023 research subset, version 2",
        "license": "Local research use; retain SoccerNet terms and base checkpoint license",
        "note": "On 49 hand-checked frames from five broadcast clips it found the ball in 62% of visible-ball frames at 0.12 confidence, against 42% for football_v5. SD footage still loses the ball often.",
    },
    "players_v1": {
        "name": "Players and referee v1", "purpose": "Referee finder (every other sample); its ball and player classes are not used",
        "path": ROOT / "models/players_v1/players_v1.pt", "classes": ["ball", "goalkeeper", "player", "referee"],
        "source": "Private Kaggle run on Roboflow football-players-detection (372 Bundesliga frames)", "license": "CC BY 4.0 data, AGPL-3.0 base",
        "note": "Referee mAP50 0.97 in its own test split. On five other broadcasts at 960 px and 0.5 confidence its referee boxes found 10 of 23 officials with 1 box on a player; soccernet_broadcast found 4. Its player boxes are weak outside Bundesliga (recall 0.81), so it is not a player detector.",
    },
    "coco_medium": {
        "name": "COCO medium (players and ball)", "purpose": "Default player detector at 1280 px; its ball class is the second ball source",
        "path": ROOT / "models/coco_medium/yolo11m.pt", "classes": ["person", "sports ball"],
        "source": "Ultralytics pretrained YOLO11m", "license": "AGPL-3.0",
        "note": "On 60 hand-checked broadcast frames, adding it to soccernet_broadcast raised ball recall from 62% to 78% at 0.12 confidence; player recall 97.0% against 94.4% for YOLO11n at 800 px.",
    },
    "generic_coco": {
        "name": "Generic COCO baseline", "purpose": "Kit-independent player boxes (person class); fast player detector",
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
    if analysis.get("tracker") is not None and analysis["tracker"] not in ("bytetrack_small_ball", "botsort_camera_motion"):
        raise ValueError("Unknown tracker")
    if analysis.get("referee_model") is not None and analysis["referee_model"] not in MODELS:
        raise ValueError("Unknown referee model")
    if analysis.get("player_model") is not None and analysis["player_model"] not in MODELS:
        raise ValueError("Unknown player model")
    size = analysis.get("player_image_size")
    if size is not None and (not isinstance(size, int) or not 320 <= size <= 1600):
        raise ValueError("analysis.player_image_size must be in [320, 1600]")
    weight = analysis.get("player_ball_weight", 0)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight <= 1:
        raise ValueError("analysis.player_ball_weight must be in [0, 1]")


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
