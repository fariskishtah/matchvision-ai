"""Whole-pipeline ball benchmark on SoccerNet Tracking 2023 test clips (never used for training).
usage: sn_bench.py TEST_ZIP N_CLIPS OUT.json ['{"param": value}']
Per clip: share of frames with a visible (labelled) ball where the app's ball is within tolerance,
before gap fill (observed only) and after (observed + estimated); and how many shown balls are wrong."""
import configparser, copy, json, subprocess, sys, tempfile, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from matchvision.product.analysis import analyze_match
from matchvision.product.ball_fill import fill_ball_gaps
from matchvision.product.ball_track import track_ball
from matchvision.product.settings import load_settings

zpath, n, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
cache = Path(__file__).resolve().parent / "snbench_cache"; cache.mkdir(exist_ok=True)
z = zipfile.ZipFile(zpath); SPLIT = "test" if "test" in Path(zpath).name else "train"
seqs = sorted({p.split("/")[1] for p in z.namelist() if p.count("/") >= 2 and p.split("/")[1].startswith("SNMOT")})
step = max(1, len(seqs) // n); seqs = seqs[::step][:n]
results = json.loads(out.read_text()) if out.exists() else {}
for seq in seqs:
    if seq in results:
        continue
    info = configparser.ConfigParser(); info.read_string(z.read(f"{SPLIT}/{seq}/gameinfo.ini").decode())
    ball_ids = {int(k.split("_")[1]) for k, v in info["Sequence"].items() if k.startswith("trackletid_") and v.strip().startswith("ball")}
    gt = {}
    for line in z.read(f"{SPLIT}/{seq}/gt/gt.txt").decode().splitlines():
        f, tid, x, y, w, h = line.split(",")[:6]
        if int(tid) in ball_ids:
            gt[int(f)] = (float(x) + float(w) / 2, float(y) + float(h) / 2, max(float(w), float(h)))
    video = cache / f"{seq}.mp4"
    if not video.exists():
        with tempfile.TemporaryDirectory() as tmp:
            for name in z.namelist():
                if name.startswith(f"{SPLIT}/{seq}/img1/") and name.endswith(".jpg"):
                    (Path(tmp) / Path(name).name).write_bytes(z.read(name))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "25", "-i", f"{tmp}/%06d.jpg", "-c:v", "libx264",
                            "-crf", "14", "-pix_fmt", "yuv420p", str(video)], check=True)
    params = load_settings()["analysis"].copy()
    params.update({"pipeline_version": "10", "auto_kits": True, "device": "mps", "start_seconds": 0.0, "end_seconds": 30.0, **extra})
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        analyze_match(video, Path(tmp), params, ("#f8fafc", "#e11d48"), lambda r, *a: rows.extend(r), lambda: False)
    filled = fill_ball_gaps(copy.deepcopy(rows))
    tracked = fill_ball_gaps(track_ball(copy.deepcopy(rows), 1920, 1080))
    def score(rs, statuses):
        visible = hit = shown = wrong = 0
        for r in rs:
            g = gt.get(r["frame_number"] + 1)
            has = r["ball_status"] in statuses and r.get("ball_x") is not None
            ok = bool(g and has and ((r["ball_x"] - g[0]) ** 2 + (r["ball_y"] - g[1]) ** 2) ** .5 <= max(12, 2 * g[2]))
            visible += bool(g); hit += ok; shown += has; wrong += has and not ok
        return {"visible": visible, "found": hit, "recall": round(hit / max(1, visible), 3), "shown": shown, "wrong": wrong}
    for r in rows: r.pop("players", None)
    results[seq] = {"samples": len(rows), "raw": score(rows, {"observed"}), "filled": score(filled, {"observed", "estimated"}),
                    "tracked": score(tracked, {"observed", "estimated"})}
    print(seq, results[seq], flush=True)
    out.write_text(json.dumps(results, indent=1))
tot = lambda k, m: sum(r[k][m] for r in results.values())
for k in ("raw", "filled", "tracked"):
    print(k, "recall", round(tot(k, "found") / max(1, tot(k, "visible")), 3), "wrong share", round(tot(k, "wrong") / max(1, tot(k, "shown")), 3),
          "clips >= 90%:", sum(r[k]["recall"] >= .9 for r in results.values()), "/", len(results))
