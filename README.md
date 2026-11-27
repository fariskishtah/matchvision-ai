# MatchVision AI

Advanced Football Match Analysis, Possession Estimation & Expected Goals Intelligence. University Project 05 for Faris Mohamed Kishtah.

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

