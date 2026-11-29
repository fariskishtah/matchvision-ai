# Models and metrics

The installed detector options include the generic YOLO model and local football checkpoints v4 and v5. The generic model detects people and sports balls. The football checkpoints expose ball, red and white candidate classes. Runtime team estimates use kit colors and temporal votes. Track IDs are temporary and reset across detected cuts.

Ball coverage counts model observations. Possession reports unknown and contested frames and uses time ranges to show reviewed sequences. The local goal regression in [evaluation](evaluation/) does not measure independent generalization.

The existing StatsBomb model uses distance, angle, body part and technique on manually located 11-a-side video shots. Its saved match-disjoint event-data test has 325 shots, Brier score 0.07876 and ROC-AUC 0.77268. These are archived model results. Cumulative xG includes only shots with supported estimates.

Manual calibration can project the detected feet within the four marked landmarks on one sampled frame after checking a fifth landmark. Automatic shots, automatic xG, cross-frame pitch calibration, heatmaps, passing reconstruction, xT and xA require additional validated inputs.
