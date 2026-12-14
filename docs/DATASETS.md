# Dataset and rights register

| Source | Intended use | Access and rights | Current state |
|---|---|---|---|
| [SoccerNet data](https://www.soccer-net.org/data) | Tracking/ball/pitch research and broadcast validation | Gated research footage stays local under the SoccerNet NDA | Tracking excerpts and authorized 720p tests from LaLiga, Premier League, and Bundesliga. See [broadcast validation](../evaluation/broadcast_multileague_dec13.md). |
| [StatsBomb Open Data](https://github.com/hudl/open-data) | Event-data xG | Public research data; source and logo attribution required for published analysis | 64 matches from 2018 World Cup (competition 43, season 3), 184 MiB locally |
| [Kaggle football players and ball](https://www.kaggle.com/datasets/bishoykamel97/football-players-and-ball-detection) | Detection and jersey crop pilot | Kaggle metadata says Apache-2.0; embedded Roboflow export says CC BY 4.0. Original clip rights are unclear, so keep data and weights private pending rights review | Downloaded 133 MiB: 490 images, four source clips, three polygon classes; 404/58/28 original splits leak clips across splits |
| [Roboflow Sports soccer example](https://github.com/roboflow/sports/blob/main/examples/soccer/README.md) | Detector baseline research | Code license does not establish rights for every linked dataset or weight | Not acquired |
| Local broadcast footage | Video inference and manual evaluation | Rights depend on source | Existing Egyptian youth and CAF Champions League clips featuring Al Ahly. Egyptian Premier League footage is still pending. |

The generic COCO YOLO baseline can detect `person` and `sports ball`; its pretrained checkpoint is **not** football fine-tuning. The private Kaggle pilot re-splits the four clips by source video: two train, one validation, one test. The tiny clip count and disputed rights limit claims. A possession score additionally needs human-reviewed possession intervals. StatsBomb events are a separate modality; a model trained on events cannot be assigned to arbitrary uploaded video without validated shot detection and calibration.

