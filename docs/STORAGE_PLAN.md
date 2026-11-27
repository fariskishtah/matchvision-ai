# Storage plan

Only 19 GiB was free at the initial inspection. The initial working limit is **8 GiB additional local storage**; no SoccerNet archive will be downloaded. Recheck `df -h .` before new downloads. Keep event data in `data/`, model files in `models/`, and temporary video outputs in `outputs/` (all excluded from Git).

| Category | Initial budget | Measured current download |
|---|---:|---:|
| Source video | 1 GiB | Four clips within 133 MiB football dataset |
| Extracted frames and labels | 1 GiB | 490 images plus labels within same 133 MiB |
| Training datasets | 1 GiB | Football dataset 133 MiB; StatsBomb 184 MiB; jersey crops measured locally |
| Weights and checkpoints | 2 GiB | Kaggle detector 5.5 MB; educational CNN and xG model under 1 MB |
| Temporary annotated video | 1 GiB | Smoke outputs under 1 MB |
| Dependencies and caches | 2 GiB | Project virtual environment 1.4 GiB |

Delete only project-generated temporary data after verifying it is no longer needed; never delete source footage supplied by the user.

