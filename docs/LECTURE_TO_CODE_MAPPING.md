# Lecture to code mapping

| Lecture | Concept | Implementation | Code location | Experiment | Possible instructor question |
|---|---|---|---|---|---|
| L1 | Forward pass and cross entropy | Two-class jersey logits | `SmallCNN.forward`, `criterion` in `education/train_cnn_step_by_step.py` | Compare train and validation loss | Why are logits passed directly to CrossEntropyLoss? |
| L1 | Backpropagation | Explicit gradient and weight update | `loss.backward()`, `optimizer.step()` | Change learning rate | What does zero_grad clear? |
| L1 | Mini batches | DataLoader batching | `train_loader` | Change batch size 16 to 8 | Does a smaller batch mean more updates per epoch? |
| L1 | Regularization | Dropout in classifier | `SmallCNN.classifier` | 0.25 to 0.5 | Why is dropout disabled in evaluation? |
| L3 | Convolution and pooling | Two convolution blocks | `SmallCNN.features` | Filters 16 to 24 | How does channel count affect parameters? |
| L3 | Object detection | YOLO person and sports-ball inference | `analyze_video` in `src/matchvision/pipeline.py` | Confidence 0.25 to 0.4 | Why is generic sports-ball recall uncertain? |
| L2 | Temporal dependencies | Current possession uses simple state smoothing | `PossessionEstimator.update` | Confirmation 3 to 5 | Why is this not an RNN? |
| L4 | Generative models | No implementation | N/A | N/A | Why should synthetic footage not replace real test video? |
| L5 and L6 | RL/Q learning | No implementation | N/A | N/A | Why is possession estimation not an RL agent? |

