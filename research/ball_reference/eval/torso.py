import json, math, sys
from pathlib import Path
import cv2
from ultralytics import YOLO
sys.path.insert(0, "scripts")
import evaluate_ball_detectors as E
REF = Path.home() / "Developer/matchvision-media/reference/ball"
frames = json.load(open(REF / "candidates.json"))
labels = {k: v for k, v in json.load(open(REF / "labels.json")).items() if not k.startswith("_") and v != "unclear"}
coco = YOLO("models/coco_medium/yolo11m.pt"); sn = YOLO("models/detector_snmot_ball/best.pt")
def torso_hit(x, y, players, lo=.1, hi=.55, side=.2):
    for x1,y1,x2,y2 in players:
        w, h = x2-x1, y2-y1
        if x1 + side*w <= x <= x2 - side*w and y1 + lo*h <= y <= y1 + hi*h: return (x1,y1,x2,y2)
rows = []
for k, lab in labels.items():
    img = cv2.imread(str(REF / frames[k]["image"]))
    players = coco.predict(img, imgsz=1280, conf=.25, classes=[0], device="mps", verbose=False)[0].boxes.xyxy.tolist()
    b = lab["ball"]; gt = frames[k]["candidates"][b] if isinstance(b, int) else b
    if gt:
        hit = torso_hit(gt["x"], gt["y"], players)
        rows.append(("true", k, hit and round(gt["size"]/(hit[3]-hit[1]), 2)))
    for p in E.predict(sn, [1], img, 1280, False):
        if p[3] < .1 or (gt and math.hypot(p[0]-gt["x"], p[1]-gt["y"]) < 15): continue
        hit = torso_hit(p[0], p[1], players)
        rows.append(("false", k, hit and round(p[2]/(hit[3]-hit[1]), 2)))
t = [r for r in rows if r[0] == "true"]; f = [r for r in rows if r[0] == "false"]
print("true balls in torso:", [r for r in t if r[2]], f"of {len(t)}")
print("false candidates in torso:", sum(1 for r in f if r[2]), "of", len(f), sorted(r[2] for r in f if r[2]))
