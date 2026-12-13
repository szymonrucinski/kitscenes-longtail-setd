# Metrics and numbers

This page lists the official scores, the metric definitions, and every local number used in this repository. Local numbers come from our own tools and are not official.

## Official leaderboard

World Modeling track, NeurIPS 2026. Placing: 2nd.

| Entry | PQ | EMC | MMS | EMC × MMS | L2 mean, m | L2 median, m |
|---|---|---|---|---|---|---|
| Set-C | 100.00 | 0.50 | 5.81 | 2.880 | 3.03 | 2.27 |
| Set-D | 100.00 | 0.63 | 5.81 | 3.640 | 3.03 | 2.27 |

- PQ is 100.00 on all 7 scenario types: Selection, Rain, Construction, Overtaking, Intersection, Night, and Snow.
- EMC is shown rounded to two decimals: 2.880 / 5.81 = 0.50 and 3.640 / 5.81 = 0.63.
- Set-C and Set-D share one trajectory file, so MMS and L2 are equal.

## Metric definitions

These follow the challenge description in the organisers' [Space](https://huggingface.co/spaces/KIT-MRT/KITScenes-LongTail-Challenge).

| Metric | What it measures | Key rules |
|---|---|---|
| PQ | Picture quality | OneAlign rates each video. The front camera has weight 50%. Each of the other five cameras has weight 10%. |
| EMC | Ego-motion consistency | Front and rear yaw must agree. Planned speed and the speed recovered from video must be similar: (min(va, vb) + 0.5) / (max(va, vb) + 0.5) ≥ 0.5. |
| MMS | Plan quality | Base scores 10, 7, 4, 1, 0, taken from the best-matching of three references. Unmatched scores 3.5. Similarity is min(s_lat, s_long) with thresholds 1.8 m lateral and 3.6 m longitudinal, scaled with speed. |
| Ranking | | PQ first. EMC × MMS breaks ties. |

## Submission format

- 400 test scenarios, 6 cameras, 2,400 videos.
- 25 frames at 5 fps, covering 0.2 s to 5.0 s.
- One trajectory per scenario.

## Package composition

| Layer | Clips |
|---|---|
| S1b base | 1,695 |
| Set-C wave | 413 |
| Set-D wave | 292 |
| Total | 2,400 |

## Set-D generation and gate

| Quantity | Value | Source |
|---|---|---|
| Wave 1 clips | 228, pilot 16 plus 212 | `src/select_fr.py` |
| Wave 2 clips | 232, 60 retries plus 172 other-camera | `src/select2.py` |
| Generated | 460 | gate log of `fw_eval.py` |
| Passed the gate | 319, 69% | gate log of `fw_eval.py` |
| Passed, by camera | 179 front, 140 rear | [g0_changed_clips.tsv](g0_changed_clips.tsv) |
| Truly changed | 292: 179 front, 113 rear | 27 rear clips are byte-identical to Set-C |
| Median gate margin | +3.37 OneAlign points | recomputed from `g0_changed_clips.tsv` |
| Margins exactly 0 | 30 clips | recomputed from `g0_changed_clips.tsv` |

Gate margin histogram, 2-point bins, recomputed from `g0_changed_clips.tsv`:

| Margin | 0 | 0 to 2 | 2 to 4 | 4 to 6 | 6 to 8 | 8 to 10 | 10 to 12 | 12 to 14 | 14 to 16 | 16 to 18 | 18 to 20 | 20 to 22 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Clips | 30 | 68 | 85 | 55 | 46 | 16 | 8 | 4 | 2 | 3 | 1 | 1 |

## Local measurements

These numbers come from our own tools. Treat them as diagnostics, not scores.

| Measurement | Value | Note |
|---|---|---|
| Front and rear yaw correlation, real validation video | +0.88, +0.95 | Two local measurements |
| Front and rear yaw correlation, S1b | +0.075, +0.028 | First base package, not Set-C or Set-D |
| Side flow speed over plan speed | real 1.021, S1b 0.384, Set-C wave 0.434 | Reason for the Set-C wave |
| Set-C wave gate | 416 of 416 at or above S1b | OneAlign |
| Scenes failing the yaw check, local proxy | 236 before, 134 after | Optimistic. The same proxy chose the scenes. |
| Local EMC replica | Set-C 0.62958, Set-D 0.66984 | Runs far above official EMC and under-predicted the gain |
| Unsharp mask, 10-clip control | raw OneAlign 65.87 and 65.79 before, 67.54 and 67.84 after | No official A/B test |

## Checksums

| File | sha256 |
|---|---|
| Set-D `videos.zip`, 2,323,825,278 bytes | `b5d62ba1886107b342ba6cafab66b5f2349c88537c62eeccb52fafeb9d7f44dd` |
| Set-C `videos.zip` | `ed2a61d495e377512116b18868d45370a9c4bfbdc0f7ad24003d91ab6668aea0` |
| `trajectories.jsonl`, Set-C and Set-D | `3d72472969819947b4076d2b99eb2d2c625cc804ef5d859f168556b90a98b319` |
