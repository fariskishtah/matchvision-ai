"""Offline ball-selection comparison on cached detection windows (window_cache.py).
Scores the centre sample of each window against the hand label, per video.
usage: sim.py [sources e.g. sn,cm] """
import json, math, sys
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import ball_recall as br
from grass import above_grass
GRASS = json.load(open(HERE / 'window_grass.json')) if (HERE / 'window_grass.json').exists() else {}
sys.path.insert(0, str(br.ROOT / "src"))
from matchvision.product.analysis import BallMemory, merge_ball_candidates, looks_like_player_head, looks_like_player_shirt

SN_BALL, SN_REF, CM_BALL, CM_PERSON = 1, 2, 32, 0


def load(tags):
    return {t: json.load(open(HERE / f"window_{t}.json")) for t in tags}


def candidates_for(caches, key, off, W, H, ball_conf=.05, cm_weight=.7, extra_weight=1.0, use_filter=True, use_grass=False):
    """Pipeline-equivalent candidates for one sample (plus optional ball_v* source)."""
    cands, players = [], []
    for tag, cache in caches.items():
        for c, x1, y1, x2, y2, s in cache[key].get(str(off), []):
            box = (int(x1), int(y1), int(x2), int(y2))
            if tag == "sn" and c == SN_BALL and s >= ball_conf:
                cands.append({"x": (x1 + x2) / 2, "y": (y1 + y2) / 2, "confidence": s, "box": box, "source": "sn"})
            elif tag == "cm" and c == CM_BALL and s * cm_weight >= ball_conf:
                cands.append({"x": (x1 + x2) / 2, "y": (y1 + y2) / 2, "confidence": s * cm_weight, "box": box, "source": "cm"})
            elif tag == "cm" and c == CM_PERSON and s >= .25:
                players.append({"box": box, "foot_x": (x1 + x2) / 2, "foot_y": y2, "team": "A", "class": "person"})
            elif tag.startswith("bv") and c == 0 and s * extra_weight >= ball_conf:
                cands.append({"x": (x1 + x2) / 2, "y": (y1 + y2) / 2, "confidence": s * extra_weight, "box": box, "source": tag})
    cands = merge_ball_candidates(cands, max(12.0, W * .006))
    if use_filter:
        cands = [c for c in cands if not looks_like_player_head(c, players, H) and not looks_like_player_shirt(c, players)]
    if use_grass:
        top = GRASS.get(key, {}).get(str(off))
        cands = [c for c in cands if not above_grass(c["x"], c["y"], top, W, H)]
    return cands


def offsets(caches, key):
    first = next(iter(caches.values()))[key]
    return sorted(int(k) for k in first if not k.startswith("_"))


def memory_pick(seq, W, H):
    mem = BallMemory(3)
    out = None
    for i, (off, cands) in enumerate(seq):
        b = mem.update(i, cands, W, H)
        if off == 0:
            out = (b["x"], b["y"]) if b["status"] in ("observed", "predicted") and b["x"] is not None else None
    return out


def viterbi_pick(seq, W, H, theta=.08, speed=.04, lam=.6, skip=.02, max_skip=12, fill=25, min_track=3):
    """Max-score path through candidates with skip edges. Returns centre position (observed or interpolated)."""
    diag = math.hypot(W, H)
    nodes = [(t, c) for t, (off, cands) in enumerate(seq) for c in cands]
    score = [c["confidence"] - theta for _, c in nodes]
    best = list(score); prev = [-1] * len(nodes); length = [1] * len(nodes)
    by_t = defaultdict(list)
    for i, (t, _) in enumerate(nodes): by_t[t].append(i)
    for i, (t, c) in enumerate(nodes):
        for k in range(1, max_skip + 1):
            for j in by_t.get(t - k, []):
                d = math.hypot(c["x"] - nodes[j][1]["x"], c["y"] - nodes[j][1]["y"])
                reach = speed * diag * k + 20
                if d > reach: continue
                v = best[j] + score[i] - lam * d / reach - skip * (k - 1)
                if v > best[i]: best[i], prev[i], length[i] = v, j, length[j] + 1
    if not nodes: return None
    end = max(range(len(nodes)), key=lambda i: best[i])
    if best[end] <= 0 or length[end] < min_track: return None
    path = []
    while end != -1: path.append(nodes[end]); end = prev[end]
    path.reverse()
    centre = next(t for t, (off, _) in enumerate(seq) if off == 0)
    for t, c in path:
        if t == centre: return (c["x"], c["y"])
    before = [(t, c) for t, c in path if t < centre]; after = [(t, c) for t, c in path if t > centre]
    if before and after and after[0][0] - before[-1][0] <= fill:
        (ta, a), (tb, b) = before[-1], after[0]; u = (centre - ta) / (tb - ta)
        return (a["x"] + (b["x"] - a["x"]) * u, a["y"] + (b["y"] - a["y"]) * u)
    return None


def evaluate(caches, picker, refs, **kw):
    rows = []
    for ref in refs:
        key = ref["key"]
        if any(key not in c for c in caches.values()): continue
        W, H = next(iter(caches.values()))[key]["_size"]
        seq = [(off, candidates_for(caches, key, off, W, H, **{k: v for k, v in kw.items() if k in ("ball_conf", "cm_weight", "extra_weight", "use_filter", "use_grass")}))
               for off in offsets(caches, key)]
        pos = picker(seq, W, H, **{k: v for k, v in kw.items() if k not in ("ball_conf", "cm_weight", "extra_weight", "use_filter", "use_grass")})
        ok = bool(ref["ball"] and pos and br.hit(ref["ball"], *pos))
        rows.append({**ref, "ok": ok, "claimed": bool(pos) and not any(br.hit({**g, "size": 10}, *pos) for g in ref["ignore"]), "pos": pos})
    return rows


def table(rows):
    per = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        p = per[r["clip"]]
        if r["ball"]: p[0] += 1; p[1] += r["ok"]
        else: p[2] += 1; p[3] += r["claimed"]
    good = [per[c] for c in ("laliga", "efl", "dortmund", "chelsea", "clasico") if c in per]
    low = [per[c] for c in ("egypt", "caf", "ucl") if c in per]
    cells = " ".join(f"{c}:{100 * per[c][1] / max(1, per[c][0]):.0f}%({per[c][1]}/{per[c][0]})" for c in br.MATCH if c in per)
    fp = sum(p[3] for p in per.values()); empty = sum(p[2] for p in per.values())
    g = sum(p[1] for p in good) / max(1, sum(p[0] for p in good)); l = sum(p[1] for p in low) / max(1, sum(p[0] for p in low))
    return f"good {100 * g:.0f}% low {100 * l:.0f}% FP {fp}/{empty} | {cells}"




def track_pick(seq, W, H, **params):
    """The production module (matchvision.product.ball_track) on the window as one live stretch."""
    from matchvision.product.ball_track import track_stretch
    rows = [{"time_seconds": off / 25.0, "ball_candidates": [{**c, "size": max(c["box"][2] - c["box"][0], c["box"][3] - c["box"][1])} for c in cands],
             "ball_status": "unknown", "off": off} for off, cands in seq]
    track_stretch(rows, W, H, **params)
    row = next(r for r in rows if r["off"] == 0)
    return (row["ball_x"], row["ball_y"]) if row.get("ball_x") is not None else None


def misses(rows):
    return " ".join(r["key"] for r in rows if r["ball"] and not r["ok"])


if __name__ == "__main__":
    tags = (sys.argv[1] if len(sys.argv) > 1 else "sn,cm").split(",")
    caches = load(tags); refs = br.reference()
    print("memory  ", table(evaluate(caches, memory_pick, refs)))
    print("viterbi ", table(evaluate(caches, viterbi_pick, refs)))
    print("memory+g", table(evaluate(caches, memory_pick, refs, use_grass=True)))
    print("viterb+g", table(evaluate(caches, viterbi_pick, refs, use_grass=True)))
    r = evaluate(caches, track_pick, refs, use_grass=True)
    print("track+g ", table(r)); print("  misses:", misses(r))
