# MatchVision AI: controlled football video analytics pilot

Faris Mohamed Kishtah · EED475 Deep Learning · Project 05 · 27 November 2026

## Research question

Can a compact detector, simple tracking, team cues and explicit uncertainty provide a defensible foundation for football possession analysis, while a separately trained event-data model estimates shot quality?

## Data and rights

The video experiment used 490 images from four clips in the [Kaggle football players and ball dataset](https://www.kaggle.com/datasets/bishoykamel97/football-players-and-ball-detection). The embedded Roboflow export identifies three classes, Ball, Red_Team and White_Team, and says CC BY 4.0. Kaggle metadata says Apache-2.0, and the underlying video rights are unclear. The data and trained weights stay private. The supplied 404/58/28 image splits contain frames from all four clips. The pilot therefore assigned two source clips to training, one to validation, and one to testing.

The xG experiment used 64 match files from [StatsBomb Open Data](https://github.com/hudl/open-data), 2018 World Cup competition 43 season 3. StatsBomb is the source of the event data; published analysis should include the StatsBomb logo under the source terms. Files remain outside public Git. Matches were split 40/11/13 for train/validation/test with fixed seeds 42 and 43.

## Methods

An educational PyTorch CNN classifies real red and white jersey crops. It has two convolution blocks, ReLU, max pooling, dropout, and a linear output. The code exposes forward pass, cross entropy, backpropagation, optimizer update, validation and checkpoint saving. Crops from two source clips trained the model; a third clip served as validation and a fourth as test. All four clips appear to depict the same red/white team setting, so high within-dataset accuracy is not evidence of transfer to a new match.

A YOLO11n detector was fine-tuned in a private Kaggle GPU notebook on the three classes. ByteTrack provides per-frame track IDs. Team labels from the detector or color groups feed a distance-and-time possession state machine; it counts unknown frames when no reliable ball/team association exists. This is an engineering baseline, not a measured possession accuracy result.

The xG model is logistic regression using shot distance to goal center, angle subtended by goal posts, body part and technique. The metric is a probability of a goal for a StatsBomb shot event. Brier score, log loss and ROC AUC are calculated on match-disjoint held-out shots. It is not connected to arbitrary video.

## Results observed

Educational CNN: 800 training crops and 240 validation crops, three local MPS epochs. Best validation accuracy was 0.9833. On 240 crops from one held-out clip, accuracy was 1.0000. This is a narrow same-dataset result and is sensitive to the small number of source clips.

Kaggle detector version 3: Tesla T4, three epochs, batch 8, 640 px, seed 42. One source-clip test produced mAP50 0.5305 and mAP50-95 0.2658. Ball mAP50-95 was **0.0000**. A 15-epoch 800 px follow-up reached mAP50 0.7569, mAP50-95 0.4611, and ball mAP50-95 0.0994 on the same clip, but mixed polygon/box rows caused 12 test images to be skipped. The corrected-label version 5 accepted all 126 test images: mAP50 0.7354, mAP50-95 0.4472, ball mAP50 0.2885, ball mAP50-95 0.0607, ball precision 0.7688 and recall 0.1935. Its checkpoint is selected for the private package. The version 3 result informed the follow-up settings, so versions 4 and 5 are exploratory rather than untouched final tests. Ball performance remains too weak for reliable possession.

Event xG: 1,056 training shots from 40 matches, 325 validation shots from 11 matches, and 325 test shots from 13 matches. Test Brier score 0.07876, log loss 0.27708 and ROC AUC 0.77268. A constant probability equal to the training goal rate scored Brier 0.09137 on the same test shots.

Local video smoke tests: the initial three-second clip produced no ball detection and eight unknown possession states. With the selected v5 checkpoint, a 30-second run processed 375 sampled frames, detected a ball in three (0.8%), and returned unknown possession in all 375. This is a correct expression of uncertainty, not a successful possession evaluation.

## Limitations and next evidence

The detector needs more diverse, rights-cleared, match-disjoint training and test footage with ball annotations. Corrected-label ball recall is 0.1935 on one inspected test clip; tracking ID metrics, team accuracy across matches and possession interval agreement are N/A. No validated shot detector, pitch calibration or event synchronization exists, so automatic video xG, xT, xA, tactical radar and passing networks are not reported. A new independent football video test set is needed before making generalization claims.

