"""Referee-class boxes vs the checked reference: on an ignore box (referee/linesman/staff) or on a real player."""
import json, sys
from pathlib import Path
import cv2
from ultralytics import YOLO
D = Path.home() / "Developer/matchvision-media/reference/player_boxes"
ref = json.load(open(D / "candidates.json")); labels = json.load(open(D / "labels.json"))
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
for path, size, conf in [(a.split("@")[0], int(a.split("@")[1]), float(a.split("@")[2])) for a in sys.argv[1:]]:
    m = YOLO(path); rid = [i for i, n in m.names.items() if n.lower() == "referee"]
    on_ref = on_player = other = 0; ignore_total = 0; found = set()
    for key, info in ref.items():
        if key.startswith("_"): continue
        img = cv2.imread(str(D / info["image"])); c = info["candidates"]; lab = labels[key]
        valid = [c[i] for i in lab["valid"]]; ign = [c[i] for i in lab["ignore"]]; ignore_total += len(ign)
        r = m.predict(img, imgsz=size, conf=conf, classes=rid, verbose=False, device="mps")[0]
        for b in r.boxes.xyxy.tolist():
            if any(iou(b, g) >= .5 for g in ign):
                on_ref += 1; found.add((key, max(range(len(ign)), key=lambda j: iou(b, ign[j]))))
            elif any(iou(b, v) >= .5 for v in valid): on_player += 1
            else: other += 1
    print(f"{Path(path).parent.name}@{size} conf {conf}: referee boxes on referee/official {on_ref}, on a player {on_player}, elsewhere {other}; officials found {len(found)}/{ignore_total}")
