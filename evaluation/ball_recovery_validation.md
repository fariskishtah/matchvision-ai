# Ball recovery validation

Each comparison used the same uploaded source, detector, device, analysis dimensions and frame stride. Runs are stored locally. The source IDs and locations in [the reference](ball_recovery_reference.json) identify the scored frames. This is a development evaluation, not a general accuracy benchmark.

| Clip | Before | After | Possession |
|---|---|---|---|
| Mixkit 43483, close release | 0/4 correct post-contact observations; 25/60 total observed; no shot cue | 2/4 correct, source frames 92 and 94; 27/60 total observed; one shot cue from 3.754–3.837 s, Maroon | 2 frames Maroon and 58 unknown in both runs; new post-contact points are marked as release rather than control |
| Pexels 4729197, vertical drone | 0/12 correct on visually labeled visible ball frames; 120/291 total observed; 2 hits on 4 marked distractors | 6/12 correct, source frames 570 through 580 at stride 2; 6/291 total observed; no hits on the 4 marked distractors | 291/291 unknown in both runs; no justified team assignment for the recovered trajectory |
| Mixkit 41372, vertical drone | One observed position at a static marking in frame 22 | Zero observed positions and the static false hit rejected. No independently identified visible ball positions available to score. | 279/279 unknown in both runs |
| Mixkit 43499, goal regression | 53/98 observed, goal cue 6.173–6.506 s, known false ball at frame 154 rejected | Same observation count, cue and rejection | Same reviewed 49 Maroon and 49 unknown frames |

Aerial motion is aligned to the previous frame before rejecting stationary markings. A compact region must be visually supported on three consecutive sampled frames and separated from broad nearby foreground motion. Near-player occlusions and a stationary ball may remain unresolved. The close release recovers two visually supported regions after a large ball leaves the position associated with a player; later clips may have occlusions or different release geometry. Motion observations carry explicit provenance and no made-up neural confidence. They do not add possession time for a team. Shot cues require human review and do not create shots or xG automatically.

The Pexels reference positions were located using a motion-proposal scan and visually checked on decoded crops. The Mixkit close reference is a visual check of a known miss. The distractor labels identify specific positions, not all the content of those frames. The older run's 120 observations are coverage, not 120 verified mistakes.

Job timestamps (rounded seconds) were 7 → 20 for the close clip, 13 → 22 for the goal, 27 → 75 for the Mixkit aerial clip and 32 → 141 for the Pexels aerial clip. They are wall times for these runs and include encoding and local load, not an isolated detector benchmark.

## Reproduce scores

```sh
python3 evaluation/score_ball_recovery.py data/product/matchvision.sqlite3 mixkit_close c4dc9b21bff84bb6bb02462c0c7e3622 dace685b46bf4e31a8757b2290f6f880
python3 evaluation/score_ball_recovery.py data/product/matchvision.sqlite3 mixkit_aerial da5a6552d4fa4a4c8bcd9c1b2712bb03 c7b8bd4e5a3a42b8b8f1038db4fa8675
python3 evaluation/score_ball_recovery.py data/product/matchvision.sqlite3 pexels_aerial abcc24356eb04f87b20ff63ac5cd21a2 a592138fed564da4b75a530d3c07d4fd
```

Goal regression run IDs are `9e2bdd04cd664d0482de4d872e818991` and `f760e15f82484d14a0331ad199907e53`.

## Added footage

[Drone Footage of Football Match](https://www.pexels.com/video/drone-footage-of-football-match-4729197/) by Tima Miroshnichenko, downloaded through Pexels' public download link for local evaluation under the [Pexels license](https://www.pexels.com/license/). The 1920×1080, 25 fps file is 23.28 s and is kept out of Git under `data/licensed_clips/`. SHA-256 `7d0dd198063c60c7937a9bb49761c35388be9b81b790e0d8fae018c2ca1b555f`.
