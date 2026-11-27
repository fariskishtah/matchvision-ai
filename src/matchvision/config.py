"""Central student-editable configuration and validation."""
from pathlib import Path
import yaml


DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs/student_config.yaml"


def load_config(path: str | Path = DEFAULT_PATH) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    checks = {
        ("video", "max_seconds"): (1, 3600),
        ("video", "max_width"): (320, 3840),
        ("video", "frame_stride"): (1, 30),
        ("detector", "confidence"): (0.01, 0.99),
        ("detector", "iou"): (0.01, 0.99),
        ("detector", "image_size"): (320, 1280),
        ("team", "minimum_saturation"): (0, 255),
        ("team", "minimum_color_distance"): (0, 255),
        ("possession", "max_ball_player_distance_fraction"): (0.005, 0.5),
        ("possession", "confirmation_frames"): (1, 60),
        ("possession", "missing_ball_grace_frames"): (0, 60),
        ("education", "image_size"): (32, 256),
        ("education", "batch_size"): (1, 256),
        ("education", "epochs"): (1, 500),
        ("education", "learning_rate"): (1e-6, 1),
        ("education", "dropout"): (0, 0.9),
        ("education", "filters"): (4, 128),
    }
    for (section, key), (low, high) in checks.items():
        value = config[section][key]
        if not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"{section}.{key} must be between {low} and {high}")
    if config["education"]["optimizer"] not in ("adam", "sgd"):
        raise ValueError("education.optimizer must be adam or sgd")
    if config["education"]["activation"] not in ("relu", "tanh"):
        raise ValueError("education.activation must be relu or tanh")
    return config

