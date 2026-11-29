# Local architecture

React and TypeScript serve the Studio and a hash router through FastAPI on loopback. FastAPI probes uploaded media using FFprobe and stores metadata, job settings and reviews in SQLite. A single native Python process claims queued jobs, decodes sampled frames with OpenCV, runs Ultralytics and ByteTrack, and writes frame evidence in batches. FFmpeg prepares browser media and exports.

Completed runs retain their own frame records and video artifacts. Effective possession intervals and its reviewed video use the same run and a snapshot of the possession corrections. The raw video remains available. Pitch landmarks attach to a specific sampled frame and run because the camera can move. Files and SQLite live under `data/product/`.
