# Project status

Updated 27 November 2026. This file records observed outcomes; absent metrics are N/A, not zero.

| Component | Status | Evidence needed for verification |
|---|---|---|
| Player/ball inference and tracking | Real inference smoke-tested. Selected v5 checkpoint on 30 seconds: 375 sampled frames, ball in 3 frames (0.8%). ByteTrack IDs are produced but not accuracy-tested. | Broader independent evaluation |
| Referee and goalkeeper distinction | Not implemented | Football-specific labeled model |
| Team classification | Partial: unlabeled jersey color clusters | Human-labeled team crops and accuracy test |
| Ball possession | Partial: explainable heuristic with unknown frames; selected checkpoint gave 375/375 unknown frames in a 30-second run | Manually labeled possession intervals and stronger ball detection |
| Educational CNN | Trained locally on 800 real labeled crops, 240 validation crops; 3 epochs, best validation accuracy 0.9833; 240 crops from a fourth clip scored 1.0 | Cross-match team classification accuracy |
| Football detector fine-tuning on Kaggle | Private T4 v3: 3 epochs, test mAP50 0.5305, ball mAP50-95 0.0. V4: 15 epochs, 800 px, mAP50 0.7569, ball mAP50-95 0.0994, but 12 test labels skipped. Corrected v5 selected: all 126 test images accepted, mAP50 0.7354, ball mAP50-95 0.0607, ball recall 0.1935. All follow-ups exploratory because earlier test results informed them. | New independent test set and stronger ball recall |
| Event-data xG | Trained on 64 StatsBomb matches; test 325 shots from 13 matches, Brier 0.07876, AUC 0.7727 | External calibration and independent league evaluation |
| Automatic video xG | Not implemented | Validated shot detector and pitch calibration |
| xT, xA, tactical radar, passing network | Not implemented | Calibrated positions and event/track ground truth |
| Streamlit app | Match, video upload, Event xG, Student Lab and status pages opened in browser; three-second video uploaded, analyzed with private checkpoint, and export buttons rendered | Downloaded file integrity check |

