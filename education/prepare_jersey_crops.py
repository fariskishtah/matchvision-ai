"""Extract real labeled torso crops from the audited four-clip Roboflow/Kaggle dataset."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2


def prepare(source: Path, output: Path, train_per_team: int = 400, val_per_team: int = 120) -> dict:
    groups = defaultdict(list)
    for split in ("train", "valid", "test"):
        for image in (source / split / "images").glob("*.jpg"):
            group = image.name.split("_mp4-")[0]
            label = source / split / "labels" / (image.stem + ".txt")
            if label.exists():
                groups[group].append((image, label))
    if len(groups) != 4:
        raise ValueError(f"Expected four source clips; found {len(groups)}")
    keys = sorted(groups)
    assignment = {keys[0]: "train", keys[1]: "train", keys[2]: "val", keys[3]: "test"}
    counters = defaultdict(int)
    for group, pairs in sorted(groups.items()):
        split = assignment[group]
        for image_path, label_path in sorted(pairs):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            height, width = image.shape[:2]
            for line_number, line in enumerate(label_path.read_text().splitlines()):
                values = line.split()
                if len(values) < 5 or values[0] not in ("1", "2"):
                    continue
                team = "A" if values[0] == "1" else "B"
                limit = train_per_team if split == "train" else val_per_team
                if counters[(split,team)] >= limit:
                    continue
                coordinates = list(map(float, values[1:]))
                if len(coordinates) == 4:
                    cx, cy, bw, bh = coordinates
                elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
                    # This Roboflow export stores segmentation polygons despite its detection title.
                    xs, ys = coordinates[::2], coordinates[1::2]
                    bw, bh = max(xs)-min(xs), max(ys)-min(ys)
                    cx, cy = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
                else:
                    continue
                x1 = max(0, int((cx - bw/2)*width))
                x2 = min(width, int((cx + bw/2)*width))
                y1 = max(0, int((cy - bh/2)*height))
                y2 = min(height, int((cy - bh/2 + bh*0.55)*height))
                crop = image[y1:y2, x1:x2]
                if crop.shape[0] < 10 or crop.shape[1] < 6:
                    continue
                folder = output / split / team
                folder.mkdir(parents=True, exist_ok=True)
                filename = f"{image_path.stem}_{line_number}.jpg"
                cv2.imwrite(str(folder / filename), crop)
                counters[(split,team)] += 1
    return {"sequence_assignment": assignment, "crop_counts": {f"{a}/{b}": n for (a,b),n in counters.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/jersey_crops"))
    args = parser.parse_args()
    print(prepare(args.source, args.output))
