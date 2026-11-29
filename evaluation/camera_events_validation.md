# Camera and event validation

Tested on the three previously licensed Mixkit clips. Results describe these clips only. The sample annotations were made visually by one reviewer.

## Vertical drone players

Opt in to **Vertical drone · visible shadows** and set a right-edge exclusion if a bench sits there. For Mixkit 41372 the fixed exclusion was 20%. The shadow detector estimates a shared cast-shadow direction from the frame and locates body-sized regions near the corresponding shadow ends. Kit assignments are tentative and the player CSV identifies its source. This mode has not been validated for diffuse shadows, non-grass surfaces, or tilted and occluded camera views.

Run `da5a6552d4fa4a4c8bcd9c1b2712bb03` recorded 2,148 boxes in 258 of 279 frames. These are tracked box records, not unique players. On three same-clip frames excluded from parameter development, maximum one-to-one center matching within 14 px found 23 of 25 references, with 26 predicted boxes (recall 92%, precision 88.5%). The earlier full-frame detector had zero boxes. The benchmark covers the included 80% of the frame. The ball model still reported one observed ball candidate, insufficient for assigning aerial possession. All 279 frames remain unknown.

    python3 evaluation/score_aerial_players.py data/product/matchvision.sqlite3 da5a6552d4fa4a4c8bcd9c1b2712bb03

## Possession

| Clip | Before | Current |
|---|---|---|
| 43483, close-up, manually identified Maroon control at source frames 84, 88, 90 | 0/3 correctly assigned, 60/60 unknown overall | 2/3 correctly assigned, 58/60 unknown overall |
| 43499, goal, unchanged 14 selected possession labels | 12/14 raw, 14/14 reviewed, 44/98 unknown reviewed | 11/14 raw, 13/14 reviewed, 49/98 unknown reviewed |
| 41372, drone | 279/279 unknown | 279/279 unknown |

The goal disagreement added at the 6.5 s reference is a withheld assignment while the nearest team changes. That is a regression against the saved reference and not counted as an improvement. Close frames 88 and 90 independently contain observed ball detections and an in-range tracked Maroon player. An intervening predicted frame can retain the tentative association but cannot by itself confirm possession. The goal clip still rejects the known bad ball marker at source frame 154.

## Possible shots

The cue requires observed acceleration and displacement away from a tracked player with earlier nearby ball evidence. It abstains without sufficient observed positions and cannot distinguish every driven pass from a shot. It does not create an event or calculate xG automatically.

- Mixkit 43499, run `9e2bdd04cd664d0482de4d872e818991`: one cue at 6.173–6.506 s overlaps the reviewed shot. No additional cue appeared, including the tagged dribble and pass ranges. Open review seeks the existing reviewed event at 6.4 s.
- Mixkit 43483, run `c4dc9b21bff84bb6bb02462c0c7e3622`: no cue for the shot around 3.75–3.84 s. The post-release ball is missing or rejected. A 1600 px spot-check with all three local detectors did not recover a usable post-release trajectory.
- Mixkit 41372, vertical drone: possible-shot cueing is disabled. This clip is not scored as a shot-detector negative.

Total on the two standard clips: one cue matched, one labeled shot missed. This is a development check, not a general precision or recall estimate.
