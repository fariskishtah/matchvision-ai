# Lecture coverage matrix

| Concept | Lecture evidence | Code | Status |
|---|---|---|---|
| Perceptron, forward pass, nonlinear activation | L1 pp. 12-20; L3 pp. 47-53 | `education/train_cnn_step_by_step.py`, `SmallCNN.forward` | Implemented |
| Cross entropy | L1 pp. 43-46 | `nn.CrossEntropyLoss` in educational training | Implemented |
| Backpropagation and gradient descent | L1 pp. 48-63 | `loss.backward`, `optimizer.step` | Implemented |
| Learning rate, Adam and SGD | L1 pp. 68-75 | `configs/student_config.yaml`, training script | Implemented |
| Mini batches | L1 pp. 76-84 | `DataLoader` | Implemented |
| Dropout and overfitting | L1 pp. 85-99 | `SmallCNN`, validation metrics | Implemented; early stopping not yet implemented |
| Convolution, ReLU, pooling, CNN | L3 pp. 24-53 | `SmallCNN` | Implemented |
| Object detection | L3 pp. 58-61 | `src/matchvision/pipeline.py` | Baseline uses YOLO, an advanced extension beyond the slides' R-CNN examples |
| RNN, BPTT, attention | L2 pp. 16-80 | None | Studied, not used |
| VAE, GAN | L4 pp. 12-65 | None | Studied, not used |
| Q learning, DQN, policy gradient | L5 pp. 20-50; L6 pp. 2-11 | None | Studied, not used |
| Match-disjoint event data and calibrated xG | No direct coverage identified | `src/matchvision/xg.py` | Advanced statistical extension |

