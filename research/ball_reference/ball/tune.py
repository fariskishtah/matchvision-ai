"""Grid over the production tracker's parameters on the cached reference windows (sn+cm, grass filter)."""
import itertools, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import sim, ball_recall as br

caches = sim.load(["sn", "cm"]); refs = br.reference()
# Candidates do not depend on tracker parameters: build them once.
prepared = []
for ref in refs:
    key = ref["key"]
    if any(key not in c for c in caches.values()): continue
    W, H = caches["sn"][key]["_size"]
    seq = [(off, sim.candidates_for(caches, key, off, W, H, use_grass=True)) for off in sim.offsets(caches, key)]
    prepared.append((ref, seq, W, H))
print("frames", len(prepared), flush=True)


def run(**params):
    rows = []
    for ref, seq, W, H in prepared:
        pos = sim.track_pick(seq, W, H, **params)
        rows.append({**ref, "ok": bool(ref["ball"] and pos and br.hit(ref["ball"], *pos)),
                     "claimed": bool(pos) and not any(br.hit({**g, "size": 10}, *pos) for g in ref["ignore"])})
    return rows


print("memory  ", sim.table([{**ref, "ok": bool(ref["ball"] and (p := sim.memory_pick(seq, W, H)) and br.hit(ref["ball"], *p)),
                               "claimed": bool(sim.memory_pick(seq, W, H))} for ref, seq, W, H in prepared]))
grid = list(itertools.product([.03, .05, .08], [.02, .05, .15], [.1, .25], [2, 3, 4]))
for theta, link, skip, mind in grid:
    print(f"theta={theta} link={link} skip={skip} min={mind}  ", sim.table(run(theta=theta, link_cost=link, skip_cost=skip, min_detections=mind)), flush=True)
