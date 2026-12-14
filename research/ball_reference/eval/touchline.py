"""Does a long near-horizontal white line pass just above a person's feet (person stands outside the near touchline)?
Scored on the player_boxes reference: valid players flagged (bad) vs ignored officials/staff flagged."""
import json, sys
from pathlib import Path
import cv2, numpy as np
D = Path.home() / "Developer/matchvision-media/reference/player_boxes"
ref = json.load(open(D / "candidates.json")); labels = json.load(open(D / "labels.json"))

def outside_near_line(frame, box, reach=.10, span=4.0, cover=.55):
    h, w = frame.shape[:2]; x1, y1, x2, y2 = box; bw = max(8, x2 - x1)
    top = max(0, int(y2 - reach * h)); bottom = int(y2 - .15 * (y2 - y1))
    left, right = max(0, int(x1 - span * bw)), min(w, int(x2 + span * bw))
    if bottom - top < 6 or right - left < 4 * bw: return False
    band = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < 60) & (hsv[..., 2] > 165)).astype(np.uint8)
    white[:, max(0, x1 - left - 2):min(white.shape[1], x2 - left + 2)] = 0  # the person
    white = cv2.dilate(white, np.ones((11, 1), np.uint8))
    cols = white.shape[1] - (min(white.shape[1], x2 - left + 2) - max(0, x1 - left - 2))
    best = white.sum(axis=1).max() / max(1, cols)
    # Below the feet there should be no such line (the person is past the last line).
    below = frame[min(h - 1, y2 + 2):min(h, int(y2 + .06 * h)), left:right]
    if below.size:
        hb = cv2.cvtColor(below, cv2.COLOR_BGR2HSV)
        wb = cv2.dilate(((hb[..., 1] < 60) & (hb[..., 2] > 165)).astype(np.uint8), np.ones((11, 1), np.uint8))
        if wb.sum(axis=1).max() / wb.shape[1] >= cover: return False
    return best >= cover

for reach, span, cover in [(.10, 4, .55), (.10, 4, .7), (.08, 3, .6), (.12, 5, .5)]:
    vf = sf = 0; vt = st = 0; hits = []
    for key, info in ref.items():
        if key.startswith("_"): continue
        img = cv2.imread(str(D / info["image"])); c = info["candidates"]; lab = labels[key]
        for i in lab["valid"]:
            vt += 1; f = outside_near_line(img, tuple(map(int, c[i])), reach, span, cover); vf += f
            if f: hits.append(("player", key, i))
        for i in lab["ignore"]:
            st += 1; f = outside_near_line(img, tuple(map(int, c[i])), reach, span, cover); sf += f
            if f: hits.append(("official", key, i))
    print(f"reach {reach} span {span} cover {cover}: players flagged {vf}/{vt}, officials/staff flagged {sf}/{st}", [h for h in hits if h[0]=='player'][:5])
