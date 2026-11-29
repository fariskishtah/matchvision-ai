# Local regression and acceptance

Run comparison on the same licensed Mixkit sources, CPU and unchanged detector settings. Durations are whole-second differences in job timestamps.

| Source | Run ID | Source seconds | Processing seconds | Model-observed ball frames before → after | Player boxes after | Effective unknown possession |
|---|---|---:|---:|---:|---:|---:|
| 43499, field-level goal | `63e2e47cf5b44994a843a3737b59b6c5` | 8.13 | 13 | 53 → 53 / 98 | 327 | 44.9% |
| 43483, close one-on-one | `7b92da72168147319d7bab4ff48c6852` | 5.01 | 8 | 17 → 25 / 60 | 63 | 100% |
| 41372, aerial | `4903a11d23b64fe98ee60e07520eb62d` | 23.27 | 33 | 1 → 1 / 279 | 0 | 100% |

The goal regression rejects the false point at source frame 154. The existing 14 possession snapshots agree on 12 raw states and 14 reviewed states. On the seven identifiable sampled ball centers in [goal_ball_centers.json](goal_ball_centers.json), five are model-observed and within 22 pixels in both versions. Frame 96 is rejected, while frame 120 is predicted 44.2 pixels off. Frame 168 is ambiguous and excluded. The sample has no verified ball-absent frames and comes from a previously inspected video. It gives no general precision/recall or identity metrics.

Fresh browser upload: match `e35f7f73c9de4a52bd2fcad3537745ae`, analysis `3302a5932ba541fd8d684b22386fb8cd`. Playwright exercised upload, original and annotated playback, speed and overlays, possession editing, reviewed shot entry, and MP4, CSV and JSON downloads. JSON and CSV agreed on 98 frame states. FFprobe decoded the saved MP4. OCR on its frame at 0.25 seconds read “Possession: A | Ball: observed”. A restart preserved frame evidence, the correction revision and the reviewed shot. The small-sided format leaves xG null. The reviewed-shot highlight decoded as 3.71 seconds, with the forward padding clipped at the source end.

A separate Quick job `c394f3390f07412cb39c0f06c86473d9` processed 12 sampled close-up frames on MPS in five whole seconds, including worker setup and encoding. A warm six-frame v5 inference microbenchmark at 1280 px on the goal clip measured 9.61 FPS on CPU and 35.49 FPS on MPS, with roughly 439 MiB peak resident process memory across both device runs. The microbenchmark excludes decoding, tracking and encoding.

On the close-up's six manually identifiable ball centers in [close_ball_centers.json](close_ball_centers.json), three were model-observed within 22 px on the baseline (`2e16c15b7190440ea29f09c45c401063`) and five on the repeat run (`ab91a2e95cf2419cb54869f49ca94778`). The recovered points at frames 72 and 84 were 2.0 and 4.6 pixels from the reference. Frame 24 remained rejected. Neither run accepted a ball in the one labeled not-visible frame. This small development regression does not characterize general detector precision.
