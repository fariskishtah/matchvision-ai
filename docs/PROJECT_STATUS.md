# Project status

Updated 27 November 2026. This file records observed outcomes; absent metrics are N/A, not zero.

| Component | Status | Evidence needed for verification |
|---|---|---|
| Generic player/ball inference and tracking | Real inference smoke-tested on 3 seconds; 8 frames, 0 ball detections | Broader independent evaluation |
| Referee and goalkeeper distinction | Not implemented | Football-specific labeled model |
| Team classification | Partial: unlabeled jersey color clusters | Human-labeled team crops and accuracy test |
| Ball possession | Partial: explainable heuristic with unknown frames | Manually labeled possession intervals |
| Educational CNN | Trained locally on 800 real labeled crops, 240 validation crops; 3 epochs, best validation accuracy 0.9833; 240 crops from a fourth clip scored 1.0 | Cross-match team classification accuracy |
| Football detector fine-tuning on Kaggle | Private T4 pilot v3: 3 epochs, test mAP50 0.5305, ball mAP50-95 0.0. Follow-up v4: 15 epochs, 800 px, same clip mAP50 0.7569, ball mAP50-95 0.0994 (exploratory because test clip influenced v4) | New independent test set and ball recall |
| Event-data xG | Trained on 64 StatsBomb matches; test 325 shots from 13 matches, Brier 0.07876, AUC 0.7727 | External calibration and independent league evaluation |
| Automatic video xG | Not implemented | Validated shot detector and pitch calibration |
| xT, xA, tactical radar, passing network | Not implemented | Calibrated positions and event/track ground truth |
| Streamlit app | Match, video upload, Event xG, Student Lab and status pages opened in browser; three-second video uploaded, analyzed with private checkpoint, and export buttons rendered | Downloaded file integrity check |

