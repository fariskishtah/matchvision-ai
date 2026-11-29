# Run MatchVision locally

Install Python 3.12, uv, Node.js with npm, FFmpeg with FFprobe, and curl. Restore the local checkpoints described in [Model and metric status](MODEL_AND_METRIC_STATUS.md).

Run `./start_matchvision.sh` from the repository and open [MatchVision](http://127.0.0.1:8765). Upload a video you can analyze, enter team colors and the match format, select a detector and time range, then start analysis. In Studio, use the possession sequences to seek and review the corresponding frame. Shots and possession reviews persist when you restart.

Use Exports for reviewed and raw annotation video, frame and event CSV, and JSON. The Shots view also exports clips centered on reviewed shots. Stop with `./stop_matchvision.sh`.
