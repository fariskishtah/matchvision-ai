"""Ball detector v2: SoccerNet Tracking 2023 broadcast frames cropped at native resolution
(the ball keeps its real 6-20 px size), plus the open ball sets used for v1.
Classes: 0 ball, 1 person (players, goalkeepers and referees; context so shirts and heads are not balls)."""
import configparser, io, json, random, shutil, subprocess, sys, zipfile
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3", "huggingface_hub"], check=True)
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from ultralytics import YOLO

random.seed(7)
WORK, OUT = Path("/kaggle/working"), Path("/tmp/ball")
CROP, STEP = 960, 3            # crop size (native pixels) and frame stride inside each 750-frame clip
for split in ("train", "val"):
    (OUT / split / "images").mkdir(parents=True, exist_ok=True)
    (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
counts: dict[str, int] = {}


def write(split, name, image, labels):
    image.save(OUT / split / "images" / f"{name}.jpg", quality=92)
    (OUT / split / "labels" / f"{name}.txt").write_text("\n".join(labels))
    counts[split] = counts.get(split, 0) + 1


def yolo(cls, x, y, w, h, W, H):
    return f"{cls} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}"


# ---- SoccerNet Tracking 2023 train split ----
zpath = hf_hub_download("SoccerNet/SN-Tracking-2023", "train.zip", repo_type="dataset", local_dir="/tmp/sn")
z = zipfile.ZipFile(zpath)
seqs = sorted({n.split("/")[1] for n in z.namelist() if n.count("/") >= 2 and n.split("/")[1].startswith("SNMOT")})
val_seqs = set(random.sample(seqs, 6))
for seq in seqs:
    info = configparser.ConfigParser(); info.read_string(z.read(f"train/{seq}/gameinfo.ini").decode())
    kinds = {int(k.split("_")[1]): v.strip().split(";")[0] for k, v in info["Sequence"].items() if k.startswith("trackletid_")}
    boxes: dict[int, list] = {}
    for line in z.read(f"train/{seq}/gt/gt.txt").decode().splitlines():
        f, tid, x, y, w, h = line.split(",")[:6]
        boxes.setdefault(int(f), []).append((kinds.get(int(tid), "player"), float(x), float(y), float(w), float(h)))
    split = "val" if seq in val_seqs else "train"
    for f in range(1, 751, STEP):
        objs = boxes.get(f, [])
        try:
            frame = Image.open(io.BytesIO(z.read(f"train/{seq}/img1/{f:06d}.jpg"))).convert("RGB")
        except KeyError:
            continue
        W, H = frame.size
        balls = [o for o in objs if o[0] == "ball"]
        # one native-resolution crop that holds the ball (or a random one when no ball is labelled)
        if balls:
            _, bx, by, bw, bh = balls[0]
            left = int(min(max(0, bx + bw / 2 - random.uniform(.15, .85) * CROP), W - CROP))
            top = int(min(max(0, by + bh / 2 - random.uniform(.15, .85) * min(CROP, H)), H - min(CROP, H)))
        else:
            left, top = random.randint(0, W - CROP), random.randint(0, max(0, H - CROP))
        ch = min(CROP, H)
        crop = frame.crop((left, top, left + CROP, top + ch))
        labels = []
        for kind, x, y, w, h in objs:
            x1, y1, x2, y2 = max(x, left), max(y, top), min(x + w, left + CROP), min(y + h, top + ch)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            if kind != "ball" and (x2 - x1) * (y2 - y1) < .4 * w * h:
                continue
            if kind == "ball" and (x2 - x1) * (y2 - y1) < .6 * w * h:
                continue
            labels.append(yolo(0 if kind == "ball" else 1, x1 - left, y1 - top, x2 - x1, y2 - y1, CROP, ch))
        write(split, f"sn_{seq}_{f:06d}", crop, labels)
        # every 15th frame also as a whole frame, so the model sees broadcast context at reduced size
        if f % 15 == 1:
            labels = [yolo(0 if k == "ball" else 1, x, y, w, h, W, H) for k, x, y, w, h in objs]
            write(split, f"snfull_{seq}_{f:06d}", frame, labels)
z.close(); Path(zpath).unlink()


# ---- open ball sets (ball class only; people unlabelled there, so only ball boxes are kept) ----
def add_open(source, image, label, split, ball_classes):
    lines = []
    if label.is_file():
        for line in label.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5 and int(float(parts[0])) in ball_classes:
                lines.append("0 " + " ".join(parts[1:]))
    if not lines:
        return
    target = OUT / split / "images" / f"{source}__{image.stem}{image.suffix}"
    if not target.exists():
        target.symlink_to(image)
    (OUT / split / "labels" / f"{source}__{image.stem}.txt").write_text("\n".join(lines))
    counts[f"{source}/{split}"] = counts.get(f"{source}/{split}", 0) + 1


data = Path(snapshot_download("martinjolif/football-ball-detection", repo_type="dataset", local_dir="/tmp/rf_ball")) / "data"
for s, t in (("train", "train"), ("valid", "val")):
    for image in (data / s / "images").glob("*"):
        add_open("rf_ball", image, data / s / "labels" / f"{image.stem}.txt", t, {0})
b2b = Path(snapshot_download("Totorotibo84/box2boxcam-football-ball-detection-dataset", repo_type="dataset",
                             local_dir="/tmp/b2b", allow_patterns=["images/*", "labels/*", "*.yaml"]))
for s in ("train", "val"):
    for image in (b2b / "images" / s).glob("*"):
        add_open("b2b", image, b2b / "labels" / s / f"{image.stem}.txt", s, {0})
tiago = next(Path("/kaggle/input").rglob("ball_annotated_3k_yolov5"), None)
if tiago is not None:
    for s, t in (("train", "train"), ("valid", "val")):
        for image in (tiago / s / "images").glob("*"):
            add_open("tiago", image, tiago / s / "labels" / f"{image.stem}.txt", t, {0, 1})
print(json.dumps(counts, indent=1), flush=True)
(OUT / "ball.yaml").write_text(f"path: {OUT}\ntrain: train/images\nval: val/images\nnames:\n  0: ball\n  1: person\n")

model = YOLO("yolo11m.pt")
model.train(data=str(OUT / "ball.yaml"), imgsz=CROP, epochs=40, time=9.5, patience=15, batch=12, device=0,
            project="/tmp/runs", name="ball", cos_lr=True, close_mosaic=5, scale=.3, degrees=0, mosaic=.5,
            fliplr=.5, hsv_s=.5, hsv_v=.35, workers=4, plots=False, save_period=5)
best = Path("/tmp/runs/ball/weights/best.pt")
shutil.copy(best, WORK / "ball_v2.pt")
r = YOLO(str(best)).val(data=str(OUT / "ball.yaml"), split="val", imgsz=CROP, batch=12, device=0, plots=False)
metrics = {"images": counts, "val_seqs": sorted(val_seqs),
           "val": {"map50": float(r.box.map50), "map50_95": float(r.box.map),
                   "ball_ap50": float(r.box.ap50[0]), "precision": float(r.box.mp), "recall": float(r.box.mr)}}
(WORK / "ball_v2_metrics.json").write_text(json.dumps(metrics, indent=1))
print(json.dumps(metrics, indent=1))
