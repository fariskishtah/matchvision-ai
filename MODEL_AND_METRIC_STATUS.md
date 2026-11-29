# Models and metrics

The installed detector options include the generic YOLO model and local football checkpoints v4 and v5. The generic model detects people and sports balls. The football checkpoints expose ball, red and white candidate classes. Runtime team estimates use kit colors and temporal votes. Track IDs are temporary and reset across detected cuts.

Ball coverage counts model observations. Possession reports unknown and contested frames and uses time ranges to show reviewed sequences. The local goal regression in [evaluation](evaluation/) does not measure independent generalization.

The existing StatsBomb model uses distance, angle, body part and technique on manually located 11-a-side video shots. Its saved match-disjoint event-data test has 325 shots, Brier score 0.07876 and ROC-AUC 0.77268. These are archived model results. Cumulative xG includes only shots with supported estimates.

Manual calibration can project the detected feet within the four marked landmarks on one sampled frame after checking a fifth landmark. Automatic shot verification, automatic xG, cross-frame pitch calibration, heatmaps, passing reconstruction, xT and xA require additional validated inputs.

The overhead option is intended for near-vertical sunlit grass footage. It uses adjacent elongated shadows and compact body evidence, with a configurable right-side exclusion. For standard footage the possible-shot cue uses observed ball motion near a tracked player; an analyst must still confirm the shot and its inputs. See [camera and event validation](evaluation/camera_events_validation.md).

A camera-compensated motion track can now recover an isolated, moving overhead ball while suppressing static pitch marks. Close release recovery looks for two consistent image regions after a large detector observation near a player. Both sources appear explicitly in review. [Measured before-and-after comparison](evaluation/ball_recovery_validation.md).
