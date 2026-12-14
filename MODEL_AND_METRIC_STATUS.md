# Models and metrics

The installed detector options include the generic YOLO model and local football checkpoints v4 and v5. The generic model detects people and sports balls. The football checkpoints expose ball, red and white candidate classes. Runtime team estimates use kit colors and temporal votes. Track IDs are temporary and reset across detected cuts.

Ball coverage counts model observations. Possession reports unknown and contested frames and uses time ranges to show reviewed sequences. The local goal regression in [evaluation](evaluation/) does not measure independent generalization.

The existing StatsBomb model uses distance, angle, body part and technique on manually located 11-a-side video shots. Its saved match-disjoint event-data test has 325 shots, Brier score 0.07876 and ROC-AUC 0.77268. These are archived model results. Cumulative xG includes only shots with supported estimates.

Manual calibration can project the detected feet within the four marked landmarks on one sampled frame after checking a fifth landmark. Automatic shot verification, automatic xG, cross-frame pitch calibration, heatmaps, passing reconstruction, xT and xA require additional validated inputs.

The overhead option is intended for near-vertical sunlit grass footage. It uses adjacent elongated shadows and compact body evidence, with a configurable right-side exclusion. For standard footage the possible-shot cue uses observed ball motion near a tracked player; an analyst must still confirm the shot and its inputs. See [camera and event validation](evaluation/camera_events_validation.md).

A camera-compensated motion track can now recover an isolated, moving overhead ball while suppressing static pitch marks. Close release recovery looks for two consistent image regions after a large detector observation near a player. Both sources appear explicitly in review. [Measured before-and-after comparison](evaluation/ball_recovery_validation.md).

Shirt numbers come from macOS Vision text recognition over torso crops, confirmed only by repeated agreeing reads; their accuracy and coverage have not been measured on labelled footage. The possession headline is a split of confirmed control time with coverage reported beside it; agreement with human labels is not yet measured on a full match. See [full-match analysis](docs/PRODUCT_STATUS.md#full-match-analysis).

**Broadcast clip test (9 Dec 2026, five CC-BY club-channel clips; footage kept outside the repository).** With `football_v5`, the possession headline was available only on the 1080p LaLiga clip: 32% control coverage; in the 8 reviewed control moments the model named a team 4 times, correctly 3 times. On the 720p, SD-upscaled and close-camera clips it detects 1.5–3.2 players per frame, often splits a player into separate leg and torso boxes, and the headline correctly reports insufficient evidence. A like-for-like rerun of the Egyptian clip with `soccernet_broadcast` raised detections to 6.8 per frame and coverage to 8%, but gave all control time to one team, so the default is unchanged. Shot cues: 6 raised, 0 were shots; 3 real attempts (2 goals) were missed. No shirt number was confirmed on any clip: the detectors miss close-up players and the Vision reader fails on most broadcast crops. Each of these is measured on a small sample from a single reviewer.

**Player detector (9 Dec 2026).** `football_v5` has only `Red_Team` and `White_Team` player classes and was trained at 800 px, so it misses or splits players in other kits and at larger scales. On 20 checked frames from the five broadcast clips (231 players; Claude reviewed candidate boxes by eye; referees ignored), recall at IoU ≥ 0.5 was:

| Player detector | Recall | Precision | Fragment boxes | ms/frame (M2, MPS) |
|---|---|---|---|---|
| `football_v5` @1280 (previous default) | 0.47 | 0.56 | 81 | 22 |
| `football_v5` @640 | 0.68 | 0.82 | 33 | 12 |
| `soccernet_broadcast` @800 | 0.91 | 0.95 | 1 | 14 |
| `generic_coco` @800 (new player default) | 0.94 | 0.96 | 3 | 13 |

The reference candidates came from `soccernet_broadcast` and `generic_coco` (1280 px), which favors those models; players that no candidate covered (3) count as misses for every model. New analyses therefore take player boxes from `generic_coco` at 800 px (`player_model`, `player_image_size`) and keep `football_v5` at 1280 px for the ball only. Older jobs without `player_model` run exactly as before. Score the detectors with `scripts/evaluate_player_detectors.py ~/Developer/matchvision-media/reference/player_boxes`.

**White and pale kits (9 Dec 2026).** With whole-player boxes, a second failure became visible: the standard team rule read the saturated pixels of a torso first, so the red chest band on Zamalek's white shirt sent those players to the red team or to no team, and plain white or pale-blue shirts (Valencia 2001, Bradford) were usually left unassigned. A mostly pale torso now goes to the pale kit before the colour vote, in every analysis mode (it was already the rule in the evidence-review mode). On 186 checked player boxes from the four clips with a pale kit, this removed both wrong assignments seen and assigned the previously unassigned pale-kit players; no new wrong assignment was seen. This is a single-reviewer visual check, not a labelled accuracy figure.

**Shirt-number confirmation (9 Dec 2026).** Whole-player boxes let the reader see far more shirts, and replaying the Egyptian clip's run through it showed two confident misreads on stylised Al Ahly digits: #14 read as 74 (four times in a row) and #10 read as 31 (three of four reads). The 75% rule confirmed both. Confirmation now needs three reads that all agree, and a single disagreeing read revokes the number. On that replay the rule keeps the two correct confirmations (#5 and #10 on Zamalek) and drops the three wrong or mixed ones. Coverage falls accordingly: a correct number with one stray read is no longer shown.

**Broadcast re-runs with these fixes (9 Dec 2026).** Same clips, same settings apart from the player detector and the two fixes above; reviewed samples are the possession grids in the media folder (one reviewer, a few samples per clip).

| Clip | Players/frame | Confirmed-control coverage | Headline | Reviewed team-control samples named, correct |
|---|---|---|---|---|
| LaLiga | 8.9 → 11.5 | 32.2% → 38.0% | 77/23 → 69/31 | 4 of 8, 3 correct → same |
| UCL | 1.5 → 4.3 | 1.1% → 9.4% | insufficient | 0 of 4 → 1 of 4, correct |
| CAF | 3.2 → 5.2 | 5.4% → 6.6% | insufficient | 2 of 3, 2 correct → same |
| Egypt | 2.0 → 7.2 | 1.7% → 6.1% | insufficient | 0 of 2 → same |
| EFL (highlights) | 3.4 → 8.3 | 9.0% → 15.3% | insufficient | no grid |

Confirmed shirt numbers in the final runs: 18 tracks (16 on EFL, one each on LaLiga and Egypt), all correct by eye. More players are found, but the possession headline still clears its 20% coverage minimum only on LaLiga; on the SD clips the ball detector is now the limit. Known limits seen in the overlays: the person detector also boxes touchline staff, and a white-shirted coach takes the white kit's team (never ON BALL on these clips); a ball going out for a throw-in still counts as control; a long fast pass can raise a shot cue.
