# Sources for the numbers on the slides

Every number in the deck and in [script.md](script.md) comes from one of the sources below. Paths are relative to the repository root.

| Slide | Title | Numbers | Source |
|---|---|---|---|
| 1 | Training-free. 2nd place. | 2nd place | Organiser update to the team, 11 Dec 2026 |
| 1 | | Six-camera GIF, scene 0000058, 25 frames at 5 fps | `assets/hero-six-camera.gif` |
| 2 | Six cameras must tell one story | none | Schematic |
| 3 | Regenerate the camera that disagrees | 3 locked latent frames | `src/fw_gen.py`, `src/fw_gen.sh` with `--t-past 9` |
| 3 | | Before and after GIF, scene 0000004 | `assets/setc-vs-setd.gif`, `src/g0_changed_clips.tsv` rows `0000004/front` and `0000004/rear` |
| 4 | Quality gate: a new clip is never worse | PQ 100.00 on 7 scenario types | Official leaderboard, [README](../README.md#official-scores) |
| 4 | | 319 passed, 292 truly changed | `src/g0_changed_clips.tsv`, [README](../README.md#set-d-generation-and-gate) |
| 5 | Pick the plan with the best expected MMS | 8 sampled plans | `src/plan_pick.py`, function `l1_pick` |
| 6 | EMC×MMS rises to 3.640: 2nd place | 2.880, 3.640, EMC 0.50 and 0.63 | Official leaderboard. EMC = EMC×MMS / MMS, rounded: 2.880 / 5.81 = 0.50 and 3.640 / 5.81 = 0.63. |
| 7 | Three ideas, no training at all | none | Summary |

Numbers said only in the script:

| Number | Source |
|---|---|
| 400 scenes | Challenge rules |
| Yaw correlation about 0.9 real, 0.03 to 0.08 in S1b | Local measurement, [README](../README.md#local-measurements) |
| 413 of 416 Set-C clips | Package composition, [README](../README.md#how-the-final-package-is-built) |
| 236 to 134 failing scenes | Local proxy, optimistic |
| 460 generated | Gate log of `fw_eval.py` |
| Kinematic plan weight 1.5 | `src/plan_pick.py`, function `l1_pick` |
| MMS 5.81 | Official leaderboard |

The drawings on slides 2 and 5 are schematics and show no measured data.
