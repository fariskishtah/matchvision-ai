# Tactical view validation

## Scope

Use **Tactical** on a completed run and choose a wide live frame. Choose the centre circle or a penalty area on 11-a-side video, or enter custom coordinates. Guided coordinates assume a standard pitch layout with the far touchline at the top. Default 105 × 68 m dimensions are nominal. Mark the five points in the order shown. The first four must form a convex region. The fifth must project within 2 m of its known location. Perspective can shift the apparent left and right edges of the centre circle, so use well-defined line intersections when available.

**Save calibration** stores one anchor for that run. **Track area** estimates the motion of the field for up to 2, 4 or 6 seconds and at most 151 samples. The inspection slider shows the moving boundary. Check it against the original markings. Select two tracks to estimate their separation. The map uses the existing player detections and clips projected feet to the original region. Tracks refer to local tracker IDs. Trails omit missing samples, changes of team, and unusually large jumps. The CSV includes every accepted frame, with blank player fields if no detected feet are inside. Only the anchor persists. The preview writes no corrections.

## Measured checks

An isolated database copied from the completed Real Betis v Valencia run beginning 9441f869 contained 7,500 samples. Frame 376 at 15.04 s used a nominal centre-circle guide. Points in a 480 × 270 preview were (338,129), (457,151), (338,173), (226,151) and (338,149), normalized by the image dimensions. Saving and reading the anchor through the API, listing it, decoding the first and last frames and following the region produced the results below. Real clips were used for development. These are diagnostic checks, without independent ground-truth positions.

| Footage | Anchor time | Accepted frames | Time span | Player observations | Fifth-point error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Betis v Valencia | 15.04 s | 19 | 1.44 s | 88 | 0.83 m |
| Betis v Valencia | 45.04 s | 13 | 0.96 s | 49 | 1.12 m |
| Al Ahly v Zamalek, youth | 0 s | 12 | 0.73 s | 5 | 1.00 m |
| Mixkit aerial, saved geometry reused for a test | 0 s | 36 | 2.92 s | 29 | 1.31 m |

Every case stopped early on weak alignment. On the first clip, using a lower corner detection threshold and tighter spacing increased the accepted prefix from 4 to 19 frames. The first and last overlays were visually inspected. Feature-fit residuals are in resized image pixels and describe consistency of tracked features. The fifth-point error describes only the anchor. Neither metric quantifies player-location accuracy. No full-match running distances, speed estimates, or extrapolation across camera cuts are produced.

Run the synthetic checks with `PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_pitch_sequence.py`. The known-pan fixture translates field texture and boxes by four pixels per frame. It checks stable projection within 0.15 m, region clipping, camera and non-play boundaries, gaps, weak texture, duration, run scoping and read-only previews.
