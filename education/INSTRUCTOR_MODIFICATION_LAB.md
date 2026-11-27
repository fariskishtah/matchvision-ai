# Instructor modification lab

Use `configs/student_config.yaml` as the single control panel. Save the original file before class; after each experiment restore the listed default. For CNN exercises, use **real labeled jersey crops**, with matches separated between train and validation. Command: `uv run python education/train_cnn_step_by_step.py --data data/jersey_crops --output models/lab_run`. Compare `history.json` and the best checkpoint. For inference exercises, rerun `uv run matchvision-analyze YOUR_VIDEO --output outputs/lab_run` and compare `timeline.csv`.

| Change | Concept / exact setting and default → trial | Retrain? | Expected observation / verification |
|---|---|---|---|
| Learning rate | L1 gradient descent; `education.learning_rate` 0.001 → 0.01 | Yes | Faster or unstable loss; compare epoch curves |
| Epochs | L1 training loop; `education.epochs` 8 → 12 | Yes | More updates; compare train vs validation loss for overfitting |
| Batch size | L1 mini batches; `education.batch_size` 16 → 8 | Yes | More optimizer steps each epoch; compare duration and curves |
| Optimizer | L1 SGD/Adam; `education.optimizer` adam → sgd | Yes | Different convergence; compare validation loss |
| CNN filters | L3 convolution; `education.filters` 16 → 24 | Yes | More channels/parameters; compare model size and metrics |
| Activation | L1/L3 nonlinearities; `education.activation` relu → tanh | Yes | Different gradient behavior; compare metrics |
| Dropout | L1 regularization; `education.dropout` 0.25 → 0.5 | Yes | Often higher training loss; compare generalization |
| Image size | L3 image representation; `education.image_size` 64 → 96 | Yes | More input detail and compute; compare duration |
| Detection confidence | Inference extension; `detector.confidence` 0.25 → 0.4 | No | Fewer boxes, potentially lower ball recall; compare timeline |
| IoU threshold | Detector inference; `detector.iou` 0.5 → 0.6 | No | Different overlapping box suppression; inspect video |
| Team color gap | Heuristic extension; `team.minimum_color_distance` 35 → 50 | No | More unknown team labels; inspect annotated video |
| Possession sensitivity | Heuristic extension; `possession.max_ball_player_distance_fraction` 0.075 → 0.05 | No | More unknown possession frames; compare JSON |
| xG features | Statistical extension; `columns` in `src/matchvision/xg.py` remove `technique` | Yes | Compare match-disjoint Brier score |
| xG model | Statistical extension; `LogisticRegression` in `train_xg` → compatible sklearn classifier | Yes | Compare held-out Brier and log loss; preserve probability output |
| Processing resolution | Video inference; `video.max_width` 960 → 640 | No | Faster processing, possibly missed small ball; inspect output |

Each exercise is an independent run. Revert the control to its default after recording results. Training parameters affect only the educational CNN; the production YOLO weights are changed only by a separate fine-tuning experiment. The color and possession heuristics are not neural networks.

