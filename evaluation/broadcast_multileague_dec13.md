# Multi-competition broadcast validation

## Footage

| Competition | Match | SoccerNet half and source window | Local duration |
| --- | --- | --- | ---: |
| LaLiga | Real Madrid vs Barcelona, 23 April 2017 | Half 2, 24:00 to 30:00 | 6:00 |
| Premier League | Chelsea vs Manchester United, 7 February 2016 | Half 2, 00:00 to 05:20 | 5:20 |
| Bundesliga | Borussia Dortmund vs Bayern Munich, 19 November 2016 | Half 1, 04:52 to 10:27 | 5:35 |
| Egyptian Republic League U-2006 | Al Ahly vs Zamalek | Existing local broadcast excerpt. Focused comparison at clip seconds 86 to 101 | 0:15 checked before and after |

The three European videos came from the authorized SoccerNet 720p branch. Their source paths, pinned revision, offsets, and SHA-256 checksums are in the local run manifests. The Egyptian youth fixture and the existing CAF footage featuring Al Ahly cover different competitions. Egyptian Premier League first-team footage is still needed for validation of that league. [SoccerNet Raw HQ](https://huggingface.co/datasets/SoccerNet/SoccerNet_raw_HQ)

## Comparison protocol

The European excerpts ran through the app's upload and analysis workflow on Apple Metal. The standard inference configuration used the SoccerNet ball detector at 1280 px, the generic player detector at 800 px, and every fourth frame. The shot comparison invokes the previous and updated shot rules over the same stored detections. The shot scorer counts visible reference shots, merges a goal with a preceding on-target label from the same team within two seconds, and matches cues to references one-to-one within two seconds. It scores only cues classified as possible shots. The reference timestamps come from the source half, so the clip start offset is required. [SoccerNet Labels](https://huggingface.co/datasets/SoccerNet/SN-Labels)

```bash
uv run python scripts/evaluate_soccernet_shots.py MATCH_ID /path/to/Labels-v2.json --half 1 --offset 292
```

| Broadcast | Sampled frames with observed ball | Confirmed control coverage | Shot matches before → after | Possible-shot cues before → after |
| --- | ---: | ---: | ---: | ---: |
| Real Madrid vs Barcelona | 707 / 2,250 | 17.7% | 0 / 3 → 0 / 3 | 0 → 0 |
| Chelsea vs Manchester United | 648 / 2,000 | 14.2% | 0 / 4 → 0 / 4 | 1 → 1 |
| Borussia Dortmund vs Bayern Munich | 782 / 2,094 | 13.3% | 0 / 2 → 0 / 2 | 0 → 0 |

Observed-ball counts measure what the detector reported. The control figures measure the share of time with team-control evidence. The three full excerpts fell below the 20% coverage requirement for displaying a possession split.

## Targeted regression on Al Ahly vs Zamalek

On the same 225 frames, the old tracker boxed the head of a person on the touchline as the ball in all six observed frames from 90.267 to 90.667 s. The new head-overlap filter removed all six false observed boxes. An incorrect shot cue at 88.667 s disappeared. The actual scoring sequence still produced no matching cue. High-resolution detector probes also failed to give a trustworthy track through that release, so increasing the detector resolution alone did not repair this example.

The two local comparison videos are `exports/egypt_goal_before_dec13.mp4` and `exports/egypt_goal_after_dec13.mp4` under `~/Developer/matchvision-media`. Both cover the same 15 seconds.

## Shot review profile

Three 10-second windows were reprocessed at a 1600 px detector input on every video frame. This is the new **Shot review** profile in the upload form.

| Selected reference event | Cue from the full excerpt near event | Cue from Shot review near event |
| --- | --- | --- |
| Manchester United shot on target at 239.191 s of the Chelsea clip | No | Yes, at 239.120 s, for the correct team |
| Dortmund goal at 308.641 s of the Bundesliga clip | No | No |
| Barcelona goal at 193.647 s of the LaLiga clip | No | No |

These windows were selected around known events. The comparison measures recovery on those events. It does not establish match-wide shot accuracy or produce an xG value. The existing close-range regression clip still produces the motion-supported cue at 3.754 s with the updated shot rules.

The Chelsea window was also uploaded as a separate match entry and processed through the deployed `Shot review` profile. The worker processed all 250 frames. It flagged one cue for Manchester United at 5.920 s of the 10-second upload, 0.080 s before the SoccerNet label after applying the source offset.
