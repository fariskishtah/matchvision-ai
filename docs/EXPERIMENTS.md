# Experiment register

Observed on 27 November 2026. Kaggle notebook: [MatchVision Detector GPU Pilot](https://www.kaggle.com/code/fariskishtah/matchvision-detector-gpu-pilot), private under `fariskishtah`. The source dataset is [football players and ball detection](https://www.kaggle.com/datasets/bishoykamel97/football-players-and-ball-detection). Raw data and model weights are excluded from public Git.

| Run | Hardware and settings | Evaluation | Artifact |
|---|---|---|---|
| Educational CNN | Apple M2 MPS, 3 epochs, 800 train crops from two clips, 240 validation crops from third clip, Adam 0.001, batch 16 | Validation accuracy 0.9833; 240 crops from fourth clip accuracy 1.0000. Same narrow team setting; cross-match accuracy N/A | `models/education_cnn/best.pt`, SHA-256 `9fe2e4e968f21f78cf824f4fc6b1060434e269756575bc155b5bd6df458160df` |
| Detector v3 | Tesla T4, YOLO11n, 3 epochs, 640 px, batch 8, seed 42, about 22 seconds of training | One source-clip test mAP50 0.5305; mAP50-95 0.2658; ball mAP50-95 0.0000 | `models/detector_pilot_v3/best.pt`, SHA-256 `d2c107abbdda0ccf2811a5c1d657776e431511a64c4fc3eba058cdeaf3f781a5` |
| Detector v4 | Tesla T4, YOLO11n, 15 epochs, 800 px, batch 8, seed 42, about 96 seconds of training | Same test clip mAP50 0.7569; mAP50-95 0.4611; ball mAP50-95 0.0994. Local recheck on 114 usable images: ball precision 0.8460, recall 0.2564. **Exploratory**: test result from v3 informed v4; 12 test images had mixed polygon/box labels and were skipped. | `models/detector/best.pt`, SHA-256 `4dfe5183604e18b60de6d95b2940331633cdab54f39037faf28959892c5a199e` |
| Detector v5 | Same T4 settings as v4; all labels explicitly converted to boxes to avoid mixed-format skipping | Submitted, queued at time of this entry. No metric or checkpoint yet. Exploratory because the same test clip has been inspected. | Kaggle version 5, pending |
| Event xG | StatsBomb Open Data, 64 World Cup matches, logistic regression with match-disjoint 40/11/13 split | 325 test shots, Brier 0.07876 vs constant train-rate 0.09137; log loss 0.27708; AUC 0.77268 | `models/xg/xg_event_model.joblib`, SHA-256 `6d7f302354138574f2dc827ab5dd856f3a4e8a5caee8d3bbf4e0655d98de956d` |
| Video smoke | Apple M2 MPS, 3 seconds, eight sampled frames, generic and v3 detectors | Zero ball detections, eight unknown possession states. Not a ground-truth metric | `outputs/smoke/` and `outputs/finetuned_smoke/` |

The source clips are split 244/120/126 images by video. The original dataset's 404/58/28 folders intermix clips. Version 5 repairs the label format, but a new independent video set is still required for a final detector score.

