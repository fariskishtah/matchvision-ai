"""Train a separate event-data expected-goals model on match-disjoint StatsBomb shots."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

BASE = "https://raw.githubusercontent.com/hudl/open-data/master/data"


def fetch_json(url: str):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def collect_shots(cache: Path, match_ids: list[int]) -> list[dict]:
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for match_id in match_ids:
        path = cache / f"{match_id}.json"
        if not path.exists():
            path.write_text(json.dumps(fetch_json(f"{BASE}/events/{match_id}.json")))
        for event in json.loads(path.read_text()):
            if event.get("type", {}).get("name") != "Shot":
                continue
            shot = event.get("shot", {})
            position = event.get("location")
            if not position or len(position) < 2:
                continue
            # StatsBomb pitch coordinates: attacking goal center at (120, 40).
            x, y = float(position[0]), float(position[1])
            a = np.array([120-x, 36-y])
            b = np.array([120-x, 44-y])
            angle = float(np.arctan2(abs(np.linalg.det(np.stack([a,b]))), np.dot(a,b)))
            rows.append({"match_id": match_id, "distance": float(np.hypot(120-x, 40-y)),
                         "angle": angle,
                         "body_part": shot.get("body_part", {}).get("name", "Unknown"),
                         "technique": shot.get("technique", {}).get("name", "Unknown"),
                         "goal": int(shot.get("outcome", {}).get("name") == "Goal")})
    return rows


def train_xg(rows: list[dict], output: Path) -> dict:
    import pandas as pd
    frame = pd.DataFrame(rows)
    if len(frame) < 100 or frame.match_id.nunique() < 10 or frame.goal.nunique() < 2:
        raise ValueError("Need at least 100 shots, 10 matches, and both outcomes")
    train_val_index, test_index = next(GroupShuffleSplit(test_size=0.2, random_state=42).split(frame, groups=frame.match_id))
    train_val = frame.iloc[train_val_index]
    test = frame.iloc[test_index]
    train_index, val_index = next(GroupShuffleSplit(test_size=0.2, random_state=43).split(train_val, groups=train_val.match_id))
    train, val = train_val.iloc[train_index], train_val.iloc[val_index]
    columns = ["distance", "angle", "body_part", "technique"]
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), ["distance", "angle"]),
        ("category", OneHotEncoder(handle_unknown="ignore"), ["body_part", "technique"]),
    ])
    model = Pipeline([("features", prep), ("logistic", LogisticRegression(max_iter=1000, random_state=42))])
    model.fit(train[columns], train.goal)

    def metrics(split):
        proba = model.predict_proba(split[columns])[:, 1]
        return {"shots": len(split), "matches": int(split.match_id.nunique()),
                "goals": int(split.goal.sum()), "brier": float(brier_score_loss(split.goal, proba)),
                "log_loss": float(log_loss(split.goal, proba, labels=[0,1])),
                "roc_auc": float(roc_auc_score(split.goal, proba)) if split.goal.nunique()==2 else None}

    baseline_probability = float(train.goal.mean())
    report = {"source": "StatsBomb Open Data", "features": columns,
              "split": "match-disjoint; fixed seeds 42 and 43", "train": metrics(train),
              "validation": metrics(val), "test": metrics(test),
              "test_constant_train_rate_brier": float(brier_score_loss(test.goal, np.full(len(test), baseline_probability))),
              "note": "Event-data xG only; no automatic matching to arbitrary video"}
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "xg_event_model.joblib")
    (output / "xg_metrics.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matches", type=Path, required=True, help="JSON array of authorized StatsBomb match IDs")
    parser.add_argument("--cache", type=Path, default=Path("data/statsbomb/events"))
    parser.add_argument("--output", type=Path, default=Path("models/xg"))
    args = parser.parse_args()
    print(json.dumps(train_xg(collect_shots(args.cache, json.loads(args.matches.read_text())), args.output), indent=2))


if __name__ == "__main__":
    main()
