# Ball detection reference and research scripts

Hand-checked ball positions on broadcast frames, and the scripts used to measure
and tune ball detection towards the target: at least 90% on good broadcasts
(LaLiga, Clasico, Dortmund, Chelsea, EFL) and 80% on the Egypt, CAF and UCL 2001 clips.
See `docs/CHECKPOINT_2026-12-13.md` for where this work stands.

## Labels

`ref1/` (60 frames) and `ref2/` (122 frames) each hold:

- `candidates.json`: detector candidates for each frame, the boxes the labels point to.
- `labels.json`: for each frame, one of:
  - a candidate index;
  - a manual `{x, y, size}`;
  - `null` (no ball visible);
  - `"unclear"`;
  - `"find"` (the ball is visible but no detector found it);
  - `{"ball": …, "ignore": […]}` to mark spare balls off the pitch.
- `check_context.json` (`ref2/` only): neighbouring-frame evidence used to resolve the hard cases.

Frame keys are `<clip>_<frame number>`. The frames themselves come from broadcast footage and stay outside Git
in `~/Developer/matchvision-media` (SoccerNet research terms and broadcast rights).

## Scripts

- `ball/ball_recall.py pipeline`: per-video ball recall of the latest stored analysis against the labels.
- `ball/window_cache.py TAG`: cache raw detections ±30 samples around each labelled frame.
  - `TAG` is `sn`, `cm`, `bv1` or `bv2`.
  - Needs the clips and the models.
- `ball/grass_cache.py`, `ball/sim.py`, `ball/tune.py`: offline comparison and parameter grid for ball
  selection over the cached windows, using the production tracker in `src/matchvision/product/ball_track.py`.
- `eval/sn_bench.py`: benchmark on SoccerNet Tracking test clips with dense ball ground truth.
- The other `eval/` scripts are earlier experiments:
  - player and referee checks;
  - touchline-staff filtering;
  - gap filling and tracker comparisons.

Cached windows, images and benchmark outputs are written next to the scripts and are ignored by Git.
