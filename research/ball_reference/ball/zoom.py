import cv2, json, sys, numpy as np
from pathlib import Path
R = Path.home() / "Developer/matchvision-media/reference/ball"
key = sys.argv[1]; idx = [int(i) for i in sys.argv[2:]]
f = cv2.imread(str(R / f"{key}.png")); c = json.load(open(R / "candidates.json"))[key]["candidates"]
s = f.shape[1] / 1280; tiles = []
for i in idx:
    x, y = int(c[i]["x"]), int(c[i]["y"]); r = round(70 * s)
    p = cv2.copyMakeBorder(f, r, r, r, r, cv2.BORDER_CONSTANT)[y:y + 2 * r, x:x + 2 * r]
    p = cv2.resize(p, (360, 360), interpolation=cv2.INTER_CUBIC); cv2.putText(p, str(i), (6, 26), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2); tiles.append(p)
cv2.imwrite(str(Path(__file__).resolve().parent / "z.jpg"), np.hstack(tiles))
