"""Grass-top profiles for every window sample of the reference frames (same window as window_cache.py)."""
import json, sys, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import ball_recall as br
from grass import grass_top
half = int(sys.argv[1]) if len(sys.argv) > 1 else 30; stride = 2
out_path = Path(__file__).parent / "window_grass.json"
cache = json.load(open(out_path)) if out_path.exists() else {}
for ref in br.reference():
    if ref["key"] in cache: continue
    cap = cv2.VideoCapture(str(br.ROOT / f"data/product.nosync/matches/{br.MATCH[ref['clip']]}/upload.mp4"))
    first = max(0, ref["frame"] - half * stride); cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    prof = {}
    for fn in range(first, ref["frame"] + half * stride + 1):
        ok, f = cap.read()
        if not ok: break
        if (fn - ref["frame"]) % stride == 0: prof[str(fn - ref["frame"])] = grass_top(f)
    cache[ref["key"]] = prof
json.dump(cache, open(out_path, "w")); print("done", len(cache))
