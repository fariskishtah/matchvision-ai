# MatchVision AI

Local football video analysis, possession review, shot intelligence and evidence exports.

## Local MatchVision product

Run `./start_matchvision.sh` from this repository and open [http://127.0.0.1:8765](http://127.0.0.1:8765). Run `./stop_matchvision.sh` to stop it. The launcher checks for `uv`, Node/npm, FFmpeg, curl, and the private football checkpoint, installs locked Python and frontend dependencies, starts the API and one native macOS analysis worker, and waits for a health response. The worker can use Apple MPS; uploads, jobs, videos, reviews, and exports are stored under `data/product/`. Nothing is published.

For a CPU-only container fallback, run `docker compose --profile cpu up --build -d` and open the same URL. Stop it with `docker compose --profile cpu down`. Stop the native instance first because both modes bind port 8765. The container stores its data separately in `data/product_cpu/` because stored file paths differ between macOS and Linux. The CPU image is much slower and may need substantial temporary disk space to build.

The web app supports upload, match metadata, queued analysis, cancellation and retry, original and annotated H.264 video, evidence-backed possession summaries, manual shot and possession review, an audit trail, and MP4/CSV/JSON exports. Its 120 × 80 pitch is for manually reviewed shot locations; it does not imply field calibration. xG is computed from the existing event model **only** for manually verified shots in 11 versus 11 matches. Other formats retain reviewed shots with xG unavailable. Studio groups possession into video-linked sequences. Tactical calibration uses five manual landmarks to map one sampled frame. Reviewed shots support highlight clips and the library compares evidence across saved runs. Possible-shot cues flag rapid releases for video review. A sunlit vertical-drone mode proposes players from bodies and cast shadows. Automatic shot verification, xT, xA, passing networks, and validated player identity are not implemented. Ball candidates and possession from the detector are unvalidated and may be wrong on different cameras or kits. See `docs/PRODUCT_STATUS.md` for measured video runs and troubleshooting.

The earlier Streamlit app, training code, reports, and checkpoints remain available below as research history.

## Current verified scope

The code contains a real YOLO/ByteTrack baseline for COCO `person` and `sports ball`, plus a private football-specific fine-tuned checkpoint when available. It also implements color-based A/B jersey grouping and a possession state machine that exposes unknown frames. A separate match-disjoint StatsBomb event-data xG trainer and an educational PyTorch CNN demonstrate course concepts. Football-specific detector training was completed on Kaggle, but ball performance and possession accuracy remain inadequate for a validated academic core; see `docs/PROJECT_STATUS.md`.

```mermaid
flowchart LR
  Video --> YOLO[Generic YOLO baseline]
  YOLO --> Tracks[ByteTrack IDs]
  Tracks --> Jersey[Unverified jersey groups]
  Tracks --> Possession[Possession state machine]
  Possession --> Studio[Streamlit dashboard]
  Events[StatsBomb event shots] --> XG[Separate xG model]
```

## Install and run

Use Python 3.12. `uv sync --python python3.12 --extra education --extra test --extra report`, then `uv run pytest -q`. For video: `uv run matchvision-analyze /path/to/authorized-match.mp4 --output outputs/run1`. If you have the private football checkpoint, run `uv run matchvision-analyze /path/to/authorized-match.mp4 --output outputs/finetuned --config configs/finetuned.yaml`. For the app: `uv run streamlit run app.py`. The first generic video run may download a COCO model. Do not redistribute weights until their rights are clear.

Educational training expects actual labeled crops under `data/jersey_crops/{train,val,test}/{A,B}/`. Keep source clips in only one split. Run `uv run python education/train_cnn_step_by_step.py --data data/jersey_crops`, then `uv run python education/evaluate_cnn.py --data data/jersey_crops`. No synthetic or unlabeled data are silently substituted.

xG training expects `data/statsbomb/match_ids.json` as a JSON array of authorized open-data match IDs: `uv run matchvision-train-xg --matches data/statsbomb/match_ids.json`. The script saves real metrics and a model in ignored `models/xg/`.

## Student defense

See `docs/LECTURE_AUDIT.md`, `docs/LECTURE_TO_CODE_MAPPING.md`, and `education/INSTRUCTOR_MODIFICATION_LAB.md`. Most parameters live in `configs/student_config.yaml`. The course lecture PDFs stay private and are ignored by Git.

## Rights and limits

See `docs/DATASETS.md`. The source code is licensed under AGPL-3.0. The project does not redistribute match footage, SoccerNet material, lecture PDFs, StatsBomb events, or pretrained checkpoints. Ultralytics software and models carry AGPL-3.0 obligations; review before deployment. Event xG does not imply automatic xG from video.

