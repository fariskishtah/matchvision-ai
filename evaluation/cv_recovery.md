# Computer vision recovery

## Frozen broadcast comparison

The comparison uses the public **SoccerNet Tracking 2023** research test split. It is independent of both Kaggle training rounds. The [protocol](cv_benchmark.json) fixes the source-frame intervals and operating points. The source contains 80 consecutive JPEG frames per excerpt, from which 40 stride-2 frames per excerpt were scored. The test portion contains 1,566 labeled player/goalkeeper boxes and 102 frames with a labeled ball across three distinct matches. Evaluation network reads used bounded HTTP ranges. The original archive is 8.7 GB. Frames, annotations, and local demo exports stay outside Git under the research-use terms.

- **SNMOT-130, match 7** has a 3.20-second broadcast goalmouth excerpt, annotated shot off target near 1.472 s.
- **SNMOT-145, match 8** has a 3.20-second broadcast goalmouth excerpt, annotated corner near 1.584 s.
- **SNMOT-196, match 11** has a 3.20-second wide broadcast excerpt, annotated clearance near 1.606 s.

Player precision/recall uses one-to-one IoU ≥ 0.5 at confidence 0.25. mAP50–95 averages 101-point interpolated AP at ten IoU thresholds, using all predictions down to confidence 0.05. Ball precision/recall uses one-to-one centers within 12 source pixels at confidence 0.12. A prediction outside tolerance counts as a false positive and leaves an unmatched reference. A frame without a source ball annotation has no positive reference. Referees are excluded from player ground truth. IDF1 globally associates identities within each excerpt at IoU ≥ 0.5. ID switches count changes of predicted ID between consecutive matched observations of the same ground-truth identity. Team accuracy uses spatially matched boxes, counts abstentions as incorrect, and uses kit colors entered from the source footage and the annotated team roles.

### Raw detector results on 120 source JPEGs

| Checkpoint/inference | Player P / R / mAP50–95 | Ball P / R | Ball FP | Matched ball mean error |
|---|---:|---:|---:|---:|
| Local football v5 | 22.7% / 14.8% / 2.9% | 11.5% / 8.8% | 69 | 1.65 px |
| Local football v4 | 28.8% / 15.2% / 3.2% | 6.0% / 4.9% | 78 | 2.09 px |
| Generic YOLO11n COCO | 79.4% / 76.6% / 43.7% | 16.7% / 19.6% | 100 | 3.37 px |
| Reco YOLO26s | 80.4% / 51.2% / 28.3% | 0.0% / 0.0% | 25 | — |
| Kaggle v1 full-frame pilot | 77.2% / 73.4% / 42.6% | 0.0% / 0.0% | 1,310 | — |
| **Kaggle v2 ball-aware crops** | **89.4% / 82.6% / 48.2%** | **57.9% / 10.8%** | **8** | 3.24 px |
| COCO + four overlapping ball tiles | 79.4% / 76.6% / 43.7% | 7.7% / 42.2% | 513 | 2.88 px |

Four overlapping tiles were tested with the fixed 63% image windows. They increased false positives and raised aggregate raw inference and scoring time from 5.7 to 18.4 s. The application ships the full-image v2 option. V2 outperforms COCO for players on all three excerpts by mAP50–95, and its ball tradeoff depends on camera content. The 11 correct raw ball observations consist of 10 from the corner and one from the clearance, with zero from the shot. Small error among successful observations does not account for misses.

### Local worker on H.264 excerpts

All results use raw evidence before analyst corrections. V2 is selectable as **SoccerNet broadcast pilot**. **Temporal evidence review** is an optional analysis profile. The previous default model and standard profile remain available.

| Model/profile | IDF1 | ID switches | Team accuracy on matched tracks | Correct / observed / labeled ball | UNKNOWN possession | Shot hits |
|---|---:|---:|---:|---:|---:|---:|
| v5, standard | 6.6% | 2 | 33/71 (46.5%) | 7 / 17 / 102 | 120/120 | 0/1 |
| COCO, standard | 66.6% | 44 | 747/1,030 (72.5%) | 18 / 39 / 102 | 116/120 | 0/1 |
| COCO, temporal review | 66.6% | 44 | 966/1,030 (93.8%) | 18 / 39 / 102 | 116/120 | 0/1 |
| v2, standard | 69.2% | 54 | 797/1,083 (73.6%) | 9 / 12 / 102 | 116/120 | 0/1 |
| v2, temporal review | 69.2% | 54 | 1,030/1,083 (95.1%) | 9 / 12 / 102 | 116/120 | 0/1 |

The temporal profile uses broad torso evidence for pale kits, expires old team evidence, and blocks assigning a team from a more distant player when the closest plausible player has unknown team. Team classification gains are a pipeline comparison on the fixed excerpt suite; the profile still needs more camera angles and similar-kit evaluation. V2 IDF1 improves modestly over COCO and switches increase. V5's low switch count accompanies very low tracking coverage. The system generated zero shot cues on the broadcast windows. Shot precision and timing error are unavailable; the one annotated shot was missed. The source does not provide human-verified possession intervals or qualified shot geometry for these excerpts, so possession accuracy and video xG are unavailable here.

| V2 temporal excerpt | Processing wall time on M2/MPS | Correct ball / labeled | Team accuracy | UNKNOWN |
|---|---:|---:|---:|---:|
| SNMOT-130 | 5.31 s | 0/31 | 94.9% | 36/40 |
| SNMOT-145 | 5.33 s | 9/31 | 96.7% | 40/40 |
| SNMOT-196 | 5.16 s | 0/40 | 86.7% | 40/40 |

### Real-video development regressions

- In the 5.005 s Mixkit 43483 one-on-one, the close release at 3.754–3.837 s persists, including two visually labeled post-kick ball observations. Two of three labeled Maroon possession moments are correct with either standard or temporal review; 58/60 total frames remain unknown.
- In the 8.133 s Mixkit 43499 goal and passing clip, the cue at 6.173–6.506 s and penalty-spot distractor rejection persist. Raw agreement on the 14 selected possession snapshots is 11/14 before and after, with no false team assignments on those snapshots. Unknown coverage rose from 56/98 to 58/98. No change was made to previously saved user corrections.
- The 23.273 s Mixkit 41372 vertical drone clip has 258/279 frames with player boxes. The annotated static distraction stays rejected and possession remains unknown for all 279 frames.
- The 23.28 s Pexels 4729197 replay (37.74 s processing) preserves 6/12 labeled ball hits, 0/4 distractor hits, and 291/291 unknown possession. The unchanged motion comparison is recorded in [ball recovery validation](ball_recovery_validation.md).
- The controlled cut assembled locally from close and broadcast footage appeared at 1.64 s. With stride 2 it was flagged at the next sampled frame (1.68 s). The tracker, team evidence, and ball state reset at cuts, and nearby cues on opposite sides of a cut have distinct merge groups.

## Training evidence

The private Kaggle kernel `fariskishtah/matchvision-cv-recovery-snmot` completed both versions on a Tesla T4. Training sampled games 4 and 6 from the official train archive and used game 9 for validation. V1 trained YOLO11n for six epochs and 69 s using 78 train and 26 validation frames. V2 ran 18 epochs at 960 input size with a 229.7 s script runtime. It used 192 train and 48 validation source frames, yielding 448 and 112 images after adding jittered ball-centered and contextual crops. V2 validation on the mixed frames/crops reported ball mAP50 0.532 and player mAP50 0.932. The frozen full-frame test table above is the appropriate comparison for video performance.

The local v2 checkpoint is `models/detector_snmot_ball/best.pt`, SHA-256 `204286a6cfe89eceb8601e8f2e7b7260215308faa37d546549191174c8a84aad`. V1 is retained at `models/detector_snmot_pilot/best.pt`, SHA-256 `3e2113dfd2cf622c9c64b7b9df28645ac3a24079fc695a472e8ea3603a167bc2`. Logs, configuration, validation results and the downloaded runtime evidence are under `outputs/cv-recovery/kaggle-v1` and `outputs/cv-recovery/kaggle-v2`.

## Application acceptance

Playwright exercised upload, model and profile selection, local processing, annotated playback, possession correction, and CSV, JSON and H.264 MP4 downloads. The reviewed video had 40 frames and a duration of 3.20 seconds. A local restart preserved the completed analysis and the correction. Annotated video requests now resolve their run and review revision so a queued byte-range request retains its original file after an edit. Playwright repeated the correction and playback flow after the fix and verified HTTP 206 for the earlier video revision. Existing Analyst tags, drawings, clips and playlists remained available. Supported 11-a-side manual shot xG and team aggregation were verified in an isolated application test.

## Reproduce

```sh
uv run python evaluation/fetch_broadcast_excerpts.py data/cv_validation
uv run python evaluation/score_cv.py data/cv_validation --weights models/detector_snmot_ball/best.pt
uv run python evaluation/score_cv.py data/cv_validation --reports outputs/cv-recovery --label soccernet_broadcast_evidence_review
PYTHONPATH=src uv run pytest -q
```

The raw scorer uses the exact official JPEGs. The application runs were assembled with FFmpeg at 25 FPS, CRF 15, and tested at width 1920 and stride 2. Run reports and browser downloads are kept locally in `outputs/cv-recovery`. Further coverage requires independent full sequences with calibrated 11-a-side shots, possession transitions, aerial and close-up labels, similar kits, occlusions, replays, and more actual camera cuts.

[SoccerNet research data and access](https://www.soccer-net.org/data) · [Tracking source and protocol](https://github.com/SoccerNet/sn-tracking) · [Reco checkpoint model card](https://huggingface.co/Dura-S/reco-yolo26s-football) · [Mixkit footage provenance](../docs/FOOTAGE_PROVENANCE.md)
