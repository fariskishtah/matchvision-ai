# MatchVision local product status

## Architecture and operation

The React/TypeScript interface is built by Vite and served by FastAPI. SQLite WAL stores metadata, jobs, sampled frame evidence, manually verified events, corrections, and artifact paths. Source video and H.264 output are ordinary managed files under `data/product/`. A single native Python worker streams frames through YOLO and ByteTrack without loading an entire video in memory. Native macOS runs can use MPS; Docker Compose provides a separate CPU data store. A job can cover up to four hours of video; uploads up to 12 GB are accepted, and free disk checks guard the Mac. Runtime folders (`data/product`, `models`, `.venv`, `frontend/node_modules`) are symlinks to `*.nosync` folders so iCloud does not sync them.

Start with `./start_matchvision.sh`, open `http://127.0.0.1:8765`, and stop with `./stop_matchvision.sh`. Required tools: Python 3.12, `uv`, Node/npm, FFmpeg, and the private `models/detector/best.pt` checkpoint. Configuration is in `configs/product.yaml`; web settings change validated defaults for later jobs. Logs are in `data/product/run/`. A model missing from the registry is not silently replaced.

If startup fails, inspect `data/product/run/api.log` and `worker.log`, check that port 8765 is free, run `uv sync --extra test` and `cd frontend && npm ci && npm run build`. For video problems, check `ffprobe` output and the job error in Match Center. CPU Compose: `docker compose --profile cpu up --build -d`; stop native services first and use `docker compose --profile cpu down` when done.

## Analyst workspace

Open a match and choose **Analyst** to add video-linked custom tags, draw timed overlays, create clips, and arrange a match playlist. T starts a tag at the playhead. In an open clip form, I and O set the in and out points. Drawings use normalized video coordinates and replay with the source clock. Clips and playlists export as H.264 MP4 with optional drawings. Events CSV includes analyst tags and Match Statistics CSV includes reviewed pass totals. Pass completion and track links use the analyst's inputs. xA requires a completed reviewed pass explicitly linked to a same-team reviewed shot with xG.

Cue decisions in **Shots & xG** can be dismissed or restored and are scoped to the current run. Cue review and analyst item edits are recorded in the correction history.

## Full-match analysis

**Overlay.** The exported video and the Studio's Original view draw the same evidence. Player boxes use team colors and read `Player #N` only for a confirmed or reviewed shirt number; otherwise `Track N`. A tracker ID is never shown as a shirt number. The ball box is magenta and solid when observed, cyan and dashed for short-gap predictions, and labelled `Ball · distant` when small or low-confidence. `ON BALL · …` appears on at most one player, only when possession is confirmed by proximity and the ball is observed.

**Shirt numbers.** `jersey_numbers.py` reads torso crops with macOS Vision every third sample, needing three reads that all agree. Any disagreeing read, a team flip, a cut or a non-play view revoke the number. Clicking a player in the Studio opens a review that sets or clears the number for that track and run only.

**Possession.** The headline is `A% – B%` over confirmed team-control time in live play. Coverage (confirmed control as a share of live time) is shown separately, and below 20% coverage or 5 s of control the headline reads *Insufficient evidence*. Contested, free-ball, unresolved and non-play time are separate timeline states. Non-play views (low pitch-green share: replays, crowd, studio) are excluded from the denominator. Overview, Possession tab, timeline CSV and match-stats CSV use the same calculation.

**Shots.** Candidates record the suspected player (track and number), release frame and source time, the next controller within 1.5 s (`likely_pass` when a teammate takes control, otherwise `possible_shot`), and a following non-play view as a replay link. Crosses and clearances need pitch geometry and stay possible shots for review. Saved shots carry `xg_source` (`reviewed_video` or imported event data).

**Long runs.** The annotated video is written in 1,500-sample H.264 segments, then concatenated. Frame rows and the checkpoint commit together, so Retry resumes from the last finished segment with fresh tracker state. Jobs report fps, ETA, elapsed time, peak memory and resume count. Runs over 4,000 sampled frames send a light timeline to the browser; the Studio fetches 60-second overlay windows, and CSV exports stream every row.

**Player detection.** Player boxes come from a kit-independent person detector (`generic_coco`, 800 px), and `football_v5` (1280 px) finds only the ball. `football_v5` knows just red and white kits, and on five broadcast clips it found 47% of checked players against 94% for the person detector; see `MODEL_AND_METRIC_STATUS.md`. Both detectors can be changed in Settings. A second model costs about 13 ms per sampled frame. Team colour is assigned from the torso; a mostly pale torso goes to the pale kit first, so stripes or trim on a white shirt do not decide the team. Staff on the touchline are also detected and can take a kit's colour when they wear it.

**Broadcast clip intake.** `scripts/ingest_broadcast_clips.py MANIFEST.json` takes clips you are authorized to process, refuses entries without a recorded permission basis or still evicted by iCloud, cuts the 5–10 minute slice to H.264 in `~/Developer/matchvision-media/clips` (outside the repository and iCloud), checks decoding at start, middle and end, writes a provenance record and uploads and queues each clip through the normal API. A template is in `~/Developer/matchvision-media/manifest.example.json`. After the runs finish, `scripts/broadcast_clip_report.py MATCH_ID…` lists ball, shirt-number, ON BALL and shot evidence with replay timestamps; `scripts/evaluate_broadcast_possession.py REFERENCE.json` scores the model's possession states against reviewed labels; `scripts/compare_models_on_reference.py VIDEO REFERENCE.json --model NAME --params-from-job JOB` reruns one clip with another detector, outside the app database, for a like-for-like comparison.

**Measured on this Mac (M2, 30 s 1080p broadcast clip, 25 fps, stride 2):**

| Check | Result |
|---|---|
| Detector only, 120 frames | CPU 11.5 fps, MPS 38.0 fps at 1280 px (CPU 19.4, MPS 58.6 at 960 px) |
| Full pipeline, warm, MPS 1280 px | 16.1 samples/s, 1.29× real time (about 93 min per 2 h at stride 2; about 65 min at stride 3) |
| Interrupt at 160 samples, resume | Checkpoint at 120; 375/375 unique frames after resume; 30.0 s video; peak RSS 596 MB |
| In-app run (MPS) | 32.6 s elapsed, peak RSS 600 MB |

The defaults stay at `football_v5`, 1280 px, stride 2. These are throughput and integrity results; no full broadcast has been processed yet, and the seek checks at kickoff, halftime and full time, plus labelled accuracy, need the two authorized full-match recordings. `football_v5` finds no players in the close-view Mixkit goal clip; earlier runs of that clip used `generic_coco`, which still flags the 6.17 s release.

## Measured validation

The prior 800-pixel evaluation on one source clip reported 0.1935 ball recall. A corrected local test set of 126 images from **that same clip** was re-evaluated at 1280 pixels: ball precision 0.5681, recall 0.3721, mAP50 0.3788, and mAP50–95 0.1300. These are exploratory source-clip measures, not independent generalization evidence. Results are in `outputs/diagnostics/evaluation_1280.json`.

The old pipeline sent the ball through ByteTrack and retained only 3 of 375 ball frames. The new pipeline retains low-confidence raw ball candidates separately from player tracking. On an 8-second broadcast sample, it marked 82 of 100 sampled frames as ball observed versus 4 of 100 before this change; possession states were A 18, B 4, contested 33, unknown 45. Those counts are **not** ground-truth accuracy and may include false ball candidates.

Three licensed real Mixkit clips were processed end to end. The 8.13-second side-view goal play yielded 88 ball-observed candidate frames out of 98, with 25 A and 73 unknown possession frames before one reviewed 0–1.2-second correction. The 5-second close-view one-on-one clip yielded 42 of 60 ball candidate frames, but all possession remained unknown. The 23.27-second aerial clip yielded 32 of 279 ball candidate frames, no player detections, and all unknown possession. This demonstrates camera/domain limits. Footage sources and terms are in `docs/FOOTAGE_PROVENANCE.md`; files stay ignored and private.

A small manual reference for the side-view goal play contains 14 half-second snapshots with visually clear possession or free ball, in `evaluation/goal_play_reference.json`. The raw model agreed with 10/14 and the one human-reviewed segment raised agreement to 12/14. It still missed clear Maroon control at 3.0 and 6.5 seconds. Run `uv run python scripts/evaluate_possession_reference.py path/to/exported-analysis.json` to reproduce. This is a selected, single-clip check by one reviewer, not independent possession accuracy or a release metric.

The side-view clip has one human-verified shot near 6.4 seconds. It is a small-sided game, so its event is recorded without xG. The event-data xG model is available for manually reviewed 11 versus 11 shots with reviewed coordinates, but no independent real-footage 11 versus 11 shot-to-xG validation was completed. The shot map uses manual shot locations. Tactical includes manually calibrated player positions for a single selected frame.

Match Center reports an evidence assessment based on the share of sampled frames containing ball candidates, people, team-assigned players, and unknown possession. It flags low coverage for review. These thresholds do not measure detection correctness or establish football analytics accuracy.

## Evidence and remaining work

The full workflow was exercised in a real browser: local start, upload, analysis job, annotated video playback, review correction, shot event, and export page. The Python suite checks the API, cancellation/retry, review, exports, video validation, and ball/possession state logic; it does not establish CV accuracy. Independent annotated sequences are still required for ball false positives, player tracking IDF1, team classification, possession state and transition accuracy, and shot precision/recall. Current shot cues require review. Automatic passes, full-sequence calibration, calibrated player heatmaps and xT remain unavailable. Reviewed shot highlights and analyst clip/playlist exports are available. See the [independent wide-camera check](../evaluation/independent_wide_validation.md) and [ball recovery comparison](../evaluation/ball_recovery_validation.md) for newer runs.

The product is an operational local beta, not a validated club-grade analytics release. Keep original model predictions and human corrections distinct when interpreting exported data.
