"""Per-video ball recall on the hand-labelled reference frames (reference/ball + ref2).
pipeline: the stored ball (after gap fill) of a completed job at that frame.
detector: the top candidate a detector config proposes on the saved frame image.
usage: ball_recall.py pipeline [JOBS_JSON]   |   ball_recall.py detector CONFIG_JSON"""
import json, sqlite3, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
REF1 = Path(__file__).resolve().parent.parent / "ref1"
REF2 = Path(__file__).resolve().parent.parent / "ref2"
MATCH = {"laliga": "01e8aa5dd44c4a31901daf044e3a174a", "efl": "9286ca48d49c4e1ca50598c19a397896",
         "dortmund": "f0c3af5a590f4bd786d93a622c57d21a", "chelsea": "b1ff205f6af842a2ad0e8d5919bc60fc",
         "clasico": "75fe300370254b28a704585880db76f9", "egypt": "421c38a76fc44466806f8b5cc1bf9059",
         "caf": "743a00805193406bba08b4fdab9521dc", "ucl": "f7ce755109754f63871d24695e3aa901"}
TARGET = {"laliga": 90, "efl": 90, "dortmund": 90, "chelsea": 90, "clasico": 90, "egypt": 80, "caf": 80, "ucl": 80}


def reference():
    """[{key, clip, frame, image, ball: {x,y,size}|None, ignore: [{x,y}]}] for every decided frame."""
    out = []
    for ref, raw_labels in ((REF1, json.load(open(REF1 / "labels.json"))), (REF2, json.load(open(REF2 / "labels.json")))):
        cands = json.load(open(ref / "candidates.json"))
        for key, lab in raw_labels.items():
            if key.startswith("_"): continue
            ball, ignore = (lab.get("ball"), lab.get("ignore", [])) if isinstance(lab, dict) and ("ball" in lab or "ignore" in lab) else (lab, [])
            if ball in ("check", "unclear", "find"): continue
            c = cands[key]["candidates"]
            if isinstance(ball, int): ball = {"x": c[ball]["x"], "y": c[ball]["y"], "size": c[ball]["size"]}
            out.append({"key": key, "clip": cands[key]["clip"], "frame": cands[key]["frame"], "image": str(ref / cands[key]["image"]),
                        "ball": ball, "ignore": [c[i] for i in ignore]})
    return out


def hit(ball, x, y):
    tol = max(12.0, 2.0 * ball["size"])
    return abs(x - ball["x"]) <= tol and abs(y - ball["y"]) <= tol


def summarise(rows, title):
    per = defaultdict(lambda: {"ball": 0, "found": 0, "empty": 0, "false": 0})
    for r in rows:
        p = per[r["clip"]]
        if r["ball"]: p["ball"] += 1; p["found"] += r["ok"]
        else: p["empty"] += 1; p["false"] += r["claimed"]
    print(f"\n{title}\n{'video':10} {'recall':>8} {'target':>7} {'frames':>7} {'empty':>6} {'FP':>4}")
    for clip in MATCH:
        if clip not in per: continue
        p = per[clip]; rec = 100 * p["found"] / max(1, p["ball"])
        print(f"{clip:10} {rec:7.0f}% {TARGET[clip]:6}% {p['found']:>3}/{p['ball']:<3} {p['empty']:>6} {p['false']:>4}{'  OK' if rec >= TARGET[clip] else ''}")
    return {k: dict(v) for k, v in per.items()}


def pipeline(jobs_override):
    from matchvision.product.ball_fill import fill_ball_gaps
    db = sqlite3.connect(f"file:{ROOT}/data/product.nosync/matchvision.sqlite3?mode=ro", uri=True); db.row_factory = sqlite3.Row
    rows, cache = [], {}
    for ref in reference():
        mid = MATCH[ref["clip"]]
        job = jobs_override.get(ref["clip"]) or db.execute(
            "SELECT id FROM jobs WHERE match_id=? AND status='completed' ORDER BY created_at DESC LIMIT 1", (mid,)).fetchone()[0]
        if job not in cache:
            frames = [dict(r) for r in db.execute("SELECT frame_number,time_seconds,ball_status,ball_x,ball_y,ball_source,possession_reason,play_state "
                                                   "FROM analysis_frames WHERE job_id=? ORDER BY frame_number", (job,))]
            fill_ball_gaps(frames); cache[job] = frames
        frames = cache[job]
        near = min(frames, key=lambda f: abs(f["frame_number"] - ref["frame"]))
        if abs(near["frame_number"] - ref["frame"]) > 6: near = {"ball_x": None}
        x, y = near.get("ball_x"), near.get("ball_y")
        claimed = x is not None
        ok = bool(ref["ball"] and claimed and hit(ref["ball"], x, y))
        rows.append({**ref, "ok": ok, "claimed": claimed and not any(hit({**g, "size": 10}, x, y) for g in ref["ignore"]), "job": job})
    return summarise(rows, "pipeline (stored ball after gap fill)"), rows


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pipeline":
        per, rows = pipeline(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
        misses = [r["key"] for r in rows if r["ball"] and not r["ok"]]
        print("\nmisses:", " ".join(misses))
