# EED475 lecture audit

Reviewed 27 November 2026. Six PDFs in the workspace were opened. Most slides are images; their content was read using page rendering and OCR, with selected slides checked visually. Page numbers below are PDF pages. OCR can misread mathematical symbols, so formulas should be checked against the slide image before quoting them in a defense.

| File | Pages | Verified topics and useful pages | Project relevance |
|---|---:|---|---|
| `EED475_Lecture 1_Introduction to Deep Learning (1).pdf` | 100 | Perceptron 12-17; activations 16-20; dense nets 25-36; loss/BCE/MSE 43-46; gradient descent 48-55; backpropagation 58-63; learning rate and optimizers 68-75; mini batches 76-84; overfitting, dropout, early stopping 85-99 | Explicit CNN training loop and student parameter lab |
| `EED475_Lecture 2_Deep Sequence Modeling.pdf` | 83 | RNNs 16-28; variable length and long dependencies 29-40; BPTT and vanishing/exploding gradients 41-54; self-attention 65-80 | Relevant to temporal football modeling, but no RNN is implemented in the current baseline |
| `EED475_Lecture 3_Deep Computer Vision.pdf` | 65 | Images as numbers 8-12; learned visual features 17-24; convolution 24-41; CNNs, ReLU and pooling 42-53; object detection/R-CNN/Faster R-CNN 58-61; segmentation 62 | Educational CNN and production detector |
| `EED475_Lecture 4_Deep Generative Modelling.pdf` | 66 | Supervised vs unsupervised 3-5; autoencoders 12-18; VAE and reparameterization 19-45; GANs 46-65 | Context only; generated footage is not used as evaluation evidence |
| `EED475_Lecture 5_Deep Reinforcement Learning.pdf` | 52 | Agent/state/action/reward 4-19; Q values and Bellman equation 20-29; DQN 31-41; policy gradients 42-50 | Context only; possession estimation is not reinforcement learning |
| `EED475_Lecture 6_Deep Reinforcement Learning_Computing Q-Table.pdf` | 11 | Q learning update 2-8; greedy selection 9; exploration vs exploitation and epsilon greedy 10-11 | Context only; no Q table appears in the current system |

The assignment catalogue was separately read. Project 05 on page 2 asks for player and ball detection/tracking, team assignment, and possession estimation. Its SoccerNet link is a suggested resource, not proof that video access is granted.

