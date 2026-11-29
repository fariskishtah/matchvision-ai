# Independent wide-camera smoke evaluation

[Aerial View of Soccer Match in African City](https://www.pexels.com/video/aerial-view-of-soccer-match-in-african-city-29623090/) by Amos Kofi Commey, public download under the [Pexels license](https://www.pexels.com/license/). The source is 1920 × 1080 at 25 FPS, 33.20 seconds. The media is local and ignored by Git. SHA-256 `b8a4bb748b9e0802b4496d767c6fb98d069cffbf9da5fe61de3290dbfbf52bea`.

Before inference, one reviewer marked 13 clearly distinguishable on-field player centers in a selected part of frame 0. The source is an oblique wide shot and uses the standard camera mode. The generic COCO checkpoint and settings were fixed before processing (`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`, 960 inference image size, 1280 processing width, stride 2, CPU, seconds 0–8). The football v5 and xG checkpoints were unchanged. Local run `c3fdd4e86b14499aaaf56673be520ca1` produced 100 sampled frames in 13 wall-clock seconds, including video preparation and encoding.

- Maximum one-to-one matching within 11 pixels on the 1100 × 618 visual reference matched 8/13 selected players. The detector had 18 person boxes across the whole first frame, including people outside the pitch. Precision was unscored because the reference is a deliberately incomplete subset.
- Two observations at 3.36 and 3.44 seconds were false positives at the same off-pitch white object. Forty frames contained rejected ball candidates, and 58 were unknown. The true ball could not be localized confidently from the visual reference, so recall is unmeasured.
- All 100 possession states were unknown. No shot cue was generated. Team assignment, temporal identity and possession accuracy were unscored on this clip.

This is an independent source but only a one-clip smoke check. The before/after development checks use the fixed sources and labels in [ball recovery validation](ball_recovery_validation.md) and [camera and event validation](camera_events_validation.md).

```sh
python3 evaluation/score_aerial_players.py data/product/matchvision.sqlite3 c3fdd4e86b14499aaaf56673be520ca1 --independent-wide
```
