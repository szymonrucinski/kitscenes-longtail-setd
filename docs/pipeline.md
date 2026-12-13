# How the Set-D pipeline works

This page explains the method behind Set-D, the entry that finished 2nd in the KITScenes LongTail Challenge at NeurIPS 2026. For the numbers, see [metrics.md](metrics.md). To rebuild the package, see [reproduce.md](reproduce.md).

## The problem we solved

A submission has 2,400 videos: 400 test scenarios, 6 cameras each, 25 frames at 5 fps. It also has one planned trajectory per scenario. The leaderboard ranks by picture quality, PQ. It breaks ties with EMC × MMS. EMC checks that the videos move the way the plan says, for example that the front and rear cameras turn the same way. MMS scores the plan against reference trajectories.

Wan 2.2 TI2V-5B generates one camera at a time. Nothing forces the six views to show the same drive. In our first base package, S1b, the yaw of the front and rear clips barely agreed. Our local measurement gave a correlation of +0.075 and +0.028, against +0.88 and +0.95 for real validation video. That gap cost EMC. PQ was already at 100.00, so any fix had to keep picture quality where it was.

## Stage 1: the S1b base package

S1b has 2,400 clips from Wan 2.2 TI2V-5B. Each clip starts from the last past frame only. Most clips use 30 denoising steps, the rest 15 or 20. A light unsharp mask, radius 1 px and amount 0.3, is applied to the final 876 × 568 frames before H.264 encoding at CRF 23.

The sharpening raised the raw OneAlign PQ in a local 10-clip control, from 65.87 and 65.79 to 67.54 and 67.84. We never ran an official A/B test of it.

`src/package.py` builds S1b. It picks one clip per scenario and camera from several candidate runs, and only clips that pass its gates qualify.

## Stage 2: Set-C fixes the slow side and rear clips

In S1b the side cameras moved too slowly for the plan. Measured as optical-flow speed against plan speed, real video gives 1.021 and S1b gave 0.384. We regenerated 416 side and rear clips with `src/wave1_gen.py`. Their ratio was 0.434. All 416 clips scored at or above their S1b clip on OneAlign.

Set-C also changed the trajectories. T1 fixes the first step of the plan. R3 reverts the end point of 7 scenes to the S1b plan. The shipped trajectory file is `src/revert_R3_chord.jsonl`. Set-C scored EMC × MMS 2.880.

## Stage 3: Set-D regenerates the camera that disagrees

Set-D keeps everything in Set-C and replaces front or rear clips where the two cameras disagree on yaw.

### Find the scenes

`src/select_fr.py` reads optical-flow statistics of the Set-C clips. For each time segment it sums the yaw of the front clip and of the rear clip. The two agree when both sums are small, or when they have the same sign and a similar size. A scene that fails this check gets one camera regenerated. The camera that disagrees with the steering sign of the plan is the one we replace. When the plan goes straight, we replace the camera with the larger yaw. The check uses no labels. Night scenes are skipped.

### Generate from the real past

`src/fw_gen.py` runs Wan 2.2 TI2V-5B with pretrained weights. It conditions on the real past, not on one frame.

1. Take the 3 real past frames at 5 fps, at t = -0.4 s, -0.2 s, and 0.0 s.
2. Interpolate them with RAFT to 9 frames at 24 fps. The last frame is the real frame at t = 0.
3. Generate 129 frames at 24 fps. The VAE maps them to 33 latent frames.
4. Lock the first 3 latent frames as clean, with timestep 0, and denoise the other 30.
5. Keep the 121 future frames and resample them to 25 frames at 5 fps.

Generation runs at 896 × 576 with 15 or 20 steps and CFG 5.0. The seed is the scenario number plus 1,000 times the retry index. The text prompt comes from the frozen plan file `src/plan_frozen.jsonl`, which is not the shipped trajectory file.

### Two waves

Wave 1 regenerated 228 clips: a pilot of 16 and then 212 more. Wave 2 regenerated 232 clips, chosen by `src/select2.py` with rules fixed before the run. It retried 60 clips that failed the gate with a new seed, and regenerated the other camera of 172 scenes that still failed the yaw check.

### The never-worse gate

`src/fw_eval.py` scores each new clip and the Set-C clip it would replace with OneAlign, once at 1 fps and once on all 25 frames. The margin is the smaller of the two differences. The clip is kept only if the margin is 0 or more. The gate has no motion term, so it cannot pick clips for EMC.

Of 460 clips, 319 passed: 179 front and 140 rear. 27 of the rear clips are byte-identical to Set-C, so 292 clips truly changed. The median margin of the kept clips was +3.37 OneAlign points.

`src/mkrepl.py` and `src/build.py` replace the kept clips inside the Set-C zip. The trajectories stay byte-identical.

## Trajectories: pick the plan with the best expected MMS

For each scenario we have 8 sampled plans from the pretrained Alpamayo2-Super 34B model and 1 plan from our own kinematic planner, `src/planner.py`. That planner uses only the past: the last speed and heading, plus a damped share of the yaw rate and acceleration over the last second.

`src/mms_track.py` scores each candidate by its weighted expected MMS against the other candidates. The kinematic plan has weight 1.5. The candidate with the highest score wins. This is not a vote. A plan wins when it lies close to many other plans under the MMS distance.

The weights were set on the train and validation splits. No test label was ever used.

## What training-free means here

Every model runs with its released weights. `fw_gen.py` loads Wan 2.2 TI2V-5B with one `from_pretrained` call and applies no adapter. Set-D uses no LoRA, no adapter, and no fine-tuned weight. OneAlign, RAFT-large, and Alpamayo2-Super are also used as released.

We did tune thresholds and selection weights on the train and validation splits. No model weight was trained or fine-tuned.

## Why the gain came from the videos

Set-C and Set-D share the trajectory file byte for byte, sha256 `3d724729…b319`. MMS is 5.81 for both. The whole rise of EMC × MMS, from 2.880 to 3.640, came from the swapped clips.

## Limits

- The cameras are still generated one at a time. Regeneration repairs disagreement after the fact.
- Night scenes were never swapped.
- The local yaw proxy dropped from 236 to 134 failing scenes. That figure is optimistic, because the same proxy chose the scenes.
