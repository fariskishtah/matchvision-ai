# Analysis settings

Settings are stored in `configs/product.yaml`. The app exposes the detector, sample stride, model input size, processing width and detector thresholds. In Upload, trim a representative test segment before running a longer clip. Lower stride samples more frames and generally costs more. A larger model input can increase processing time; check the saved evidence on that footage before deciding it helps.

When comparing matches, check the model, sample stride, analyzed time, evidence coverage and human review. xG requires the declared 11-a-side format and valid shot features. A pitch calibration requires independently measured field coordinates and applies to its selected frame.

Upload profiles select real resolution and stride settings. Quick uses 640 px and every fourth frame. Standard uses saved settings. High detail uses 1600 px and every second frame. Review first uses 960 px and every frame. CPU is the default. On a native Mac with a compatible PyTorch build you may choose Apple Metal per job.
