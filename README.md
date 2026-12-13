# Training-free six-camera world modeling, 2nd place at KITScenes LongTail 2026

[![NeurIPS 2026: 2nd place](https://img.shields.io/badge/NeurIPS%202026-2nd%20place-1F5FBF)](#result)
[![Training-free](https://img.shields.io/badge/training--free-2E7D32)](#what-training-free-means-here)
[![PQ 100.00](https://img.shields.io/badge/PQ-100.00-1D2433)](#result)
[![EMC x MMS 3.640](https://img.shields.io/badge/EMC%20%C3%97%20MMS-3.640-1D2433)](#result)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

Team Sound & Vision finished 2nd in the KITScenes LongTail Challenge at NeurIPS 2026, World Modeling track. We trained nothing. We ran the pretrained Wan 2.2 TI2V-5B video model as released, regenerated the camera clips whose motion disagreed with the other cameras, and kept a new clip only when the OneAlign quality model rated it at least as good as the old one.

<p align="center">
  <img src="assets/hero-six-camera.gif" width="672" height="292" alt="Six generated camera views of one snowy road scene, front row and rear row">
  <br><sub>Scene 0000058 from our final submission. Six generated camera views, 25 frames at 5 fps.</sub>
</p>

## Result

| PQ | EMC | MMS | EMC × MMS | L2 mean / median (m) | Placing |
|---|---|---|---|---|---|
| 100.00 | 0.63 | 5.81 | 3.640 | 3.03 / 2.27 | 2nd |

PQ is perceptual quality, EMC is ego-motion coherence, and MMS is the multi-maneuver score of the planned trajectory. The leaderboard ranks by PQ and breaks ties with EMC × MMS. PQ is 100.00 on all 7 scenario types. The EMC value is the rounded official figure.

<p align="center"><img src="assets/results.svg" width="900" alt="Official scores: PQ 100.00, EMC 0.63, MMS 5.81, EMC × MMS 3.640. Histogram of 319 quality gate margins with median plus 3.37."></p>

<p align="center">
  <img src="assets/leaderboard.png" width="900" alt="Leaderboard table of the World Modeling track with the Sound & Vision row: PQ 100.00, EMC × MMS 3.640, EMC 0.63, MMS 5.81">
  <br><sub>World Modeling leaderboard on the organisers' <a href="https://huggingface.co/spaces/KIT-MRT/KITScenes-LongTail-Challenge">Hugging Face Space</a>, with the Sound & Vision row. The table lists every submission row, so Lucifer AI appears twice. The organisers confirmed our final placing, 2nd, to the team on 11 Dec 2026.</sub>
</p>

## Our method

The challenge asks for 5 seconds of a rare driving scene: six camera videos and one planned trajectory, for each of 400 test scenarios. Each camera is generated on its own, so one view can drive differently from the others. In our generated clips the front and rear yaw barely agreed before regeneration: a local correlation of +0.03 to +0.08, against about +0.9 in real video. We close that gap in five training-free steps.

1. **Check front and rear yaw without labels.** Optical flow gives the yaw of the front and rear clips over two time segments. A scene whose two yaws disagree is flagged, and its mismatched camera is chosen for regeneration. Night scenes are skipped.
2. **Regenerate one camera from the real past.** Wan 2.2 TI2V-5B gets the 3 real past frames, interpolated to 9 frames with RAFT, and keeps them locked as 3 clean latent frames. No weight is trained.
3. **Never accept a worse clip.** A new clip replaces the old one only if its OneAlign score is not lower at 1 fps and on all 25 frames. Of 460 regenerated clips, 319 pass, with a median margin of +3.37 OneAlign points. 292 of them truly change (179 front, 113 rear). The other 27 passing rear clips are byte-identical to the clip they would replace.
4. **Pick the trajectory by expected MMS.** For each scenario, 8 Alpamayo2-Super plans and 1 kinematic plan are scored against each other, and the plan with the highest weighted expected MMS wins. A first-step correction and an exact straight chord from the origin to the end point refine it. Result: MMS 5.81, L2 mean 3.03 m, L2 median 2.27 m.
5. **Assemble and verify the package.** 2,400 videos (400 scenarios, 6 cameras each) and 400 trajectories. The format validator reports 0 errors and 0 warnings.

<p align="center"><img src="assets/pipeline.svg" width="900" alt="Pipeline: yaw check, single-camera regeneration, OneAlign gate, expected-MMS trajectory pick, package"></p>

## Before and after

<p align="center">
  <img src="assets/before-after.gif" width="608" height="428" alt="Scene 0000004, front and rear cameras. Left: before regeneration. Right: after regeneration.">
  <br><sub>Scene 0000004. Left: the original clips. Right: the front and rear clips regenerated from the real past. Both new clips passed the quality gate.</sub>
</p>

## How the final package is built

| Clips | Count | How they were made |
|---|---|---|
| Base clips | 1,695 | Wan 2.2 TI2V-5B started from the last past frame, with a light unsharp mask |
| Side and rear clips | 413 | Regenerated because the first clips moved too slowly for the plan |
| Front and rear clips | 292 | Regenerated from the real past where the yaw disagreed |
| Total | 2,400 | 400 scenarios, 6 cameras each |

## Method in detail

### The problem

A submission has 2,400 videos: 400 test scenarios, 6 cameras each, 25 frames at 5 fps, covering 0.2 s to 5.0 s. It also has one planned trajectory per scenario. EMC recovers the ego motion from the videos with optical flow and checks it against the plan. For example, the front and rear cameras must turn the same way.

Wan 2.2 TI2V-5B generates one camera at a time, so nothing forces the six views to show the same drive. In our local measurement the front and rear yaw of the generated clips correlated at +0.075 and +0.028, against +0.88 and +0.95 for real validation video. PQ was already at 100.00, so any fix had to keep picture quality where it was.

### Stage 1: base clips

`src/package.py` builds the base package of 2,400 clips from Wan 2.2 TI2V-5B. Each clip starts from the last past frame only. Most clips use 30 denoising steps, the rest 15 or 20. A light unsharp mask, radius 1 px and amount 0.3, is applied to the final 876 × 568 frames before H.264 encoding at CRF 23. In a local 10-clip control the sharpening raised raw OneAlign PQ from 65.87 and 65.79 to 67.54 and 67.84. We never ran an official A/B test of it.

### Stage 2: match the plan speed on the side and rear cameras

The side cameras moved too slowly for the plan. As optical-flow speed over plan speed, real video gives 1.021 and the base clips gave 0.384 (local measurement). `src/wave1_gen.py` regenerated 416 side and rear clips, with a ratio of 0.434. All 416 scored at or above their base clip on OneAlign.

### Stage 3: regenerate the camera that disagrees

**Find the scenes.** `src/select_fr.py` reads optical-flow statistics of the clips. For each of two time segments it sums the yaw of the front clip and of the rear clip. The two agree when both sums are small, or when they have the same sign and a similar size. A scene that fails gets one camera regenerated, chosen by vote. A straight segment gives 1 vote to the camera with the larger absolute yaw. A turning segment gives 0.5 to each camera, so a scene that fails only on turns goes to the front camera. The check uses no labels. Night scenes are skipped.

**Generate from the real past.** `src/fw_gen.py` runs Wan 2.2 TI2V-5B with pretrained weights and conditions on the real past, not on one frame.

1. Take the 3 real past frames at 5 fps, at t = -0.4 s, -0.2 s, and 0.0 s.
2. Interpolate them with RAFT to 9 frames at 24 fps. The last frame is the real frame at t = 0.
3. Generate 129 frames at 24 fps. The VAE maps them to 33 latent frames.
4. Lock the first 3 latent frames as clean, with timestep 0, and denoise the other 30.
5. Keep the 121 future frames and resample them to 25 frames at 5 fps.

Generation runs at 896 × 576 with 15 or 20 steps and CFG 5.0. The seed is the scenario number plus 1,000 times the retry index. The text prompt comes from the frozen plan file `src/plan_frozen.jsonl`, which is not the shipped trajectory file.

**Two passes.** The first pass regenerated 228 clips: a pilot of 16 and then 212 more. The second pass regenerated 232 clips chosen by `src/select2.py` with rules fixed before the run. It retried 60 clips that failed the gate with a new seed, and regenerated the other camera of 172 scenes that still failed the yaw check.

**The never-worse gate.** `src/fw_eval.py` scores each new clip and the clip it would replace with OneAlign, once at 1 fps and once on all 25 frames. The margin is the smaller of the two differences. The clip is kept only if the margin is 0 or more. The gate has no motion term, so it cannot pick clips for EMC. `src/mkrepl.py` and `src/build.py` then replace the kept clips inside the package zip and copy the trajectories unchanged.

### Stage 4: pick the trajectory by expected MMS

For each scenario we have 8 sampled plans from the pretrained Alpamayo2-Super 34B model and 1 plan from our own kinematic planner, `src/planner.py`. That planner uses only the past: the last speed and heading, plus a damped share of the yaw rate and acceleration over the last second.

`src/plan_pick.py` (function `l1_pick`) scores each candidate by its weighted expected MMS against the other candidates. The kinematic plan has weight 1.5. The highest score wins. This is not a vote: a plan wins when it lies close to many other plans under the MMS distance. The pick is then refined with a first-step correction and an exact straight chord from the origin to the end point, and 7 scenes get their end point reverted. `src/mms_track.py` sweeps the weights on the train and validation splits. No test label was used.

### What training-free means here

Every model runs with its released weights. `fw_gen.py` loads Wan 2.2 TI2V-5B with one `from_pretrained` call and applies no adapter. We use no LoRA, no adapter, and no fine-tuned weight. OneAlign, RAFT-large, and Alpamayo2-Super are also used as released. We did tune thresholds and selection weights on the train and validation splits, but no model weight was trained or fine-tuned.

### Limits

- The cameras are still generated one at a time. Regeneration repairs disagreement after the fact.
- Night scenes are never regenerated.
- The yaw check and the gate are local proxies for the official EMC and PQ, which we could only read from the leaderboard.

## Metrics and numbers

Official scores are in the [Result](#result) table. Local numbers come from our own tools and are diagnostics, not scores.

### Metric definitions

These follow the organisers' [Space](https://huggingface.co/spaces/KIT-MRT/KITScenes-LongTail-Challenge) and [benchmark page](https://kitscenes.org/benchmarks/longtail-world-modeling/).

| Metric | What it measures | Key rules |
|---|---|---|
| PQ | Perceptual quality | OneAlign rates each video. The front camera has weight 50%, each other camera 10%. |
| EMC | Ego-motion coherence | Front and rear yaw must agree. Planned and recovered trajectories are split into 0 to 3 s and 3 to 5 s and classified into steering and acceleration actions. A class counts only at similar speed: (min(va, vb) + 0.5) / (max(va, vb) + 0.5) ≥ 0.5. |
| MMS | Multi-maneuver score | A plan is scored against the best-matching reference maneuver: expert-like 10, wrong speed 7, neglect instruction 4, off road 1, crash 0. Unmatched plans score 3.5. |

### Regeneration and gate

| Quantity | Value |
|---|---|
| First pass | 228 clips (pilot 16 plus 212) |
| Second pass | 232 clips (60 retries plus 172 other-camera) |
| Regenerated | 460 |
| Passed the gate | 319, 69% |
| Passed, by camera | 179 front, 140 rear |
| Truly changed | 292: 179 front, 113 rear. 27 rear clips are byte-identical to the clip they would replace. |
| Median gate margin | +3.37 OneAlign points |
| Margins exactly 0 | 30 clips |

The per-clip margins are in `src/g0_changed_clips.tsv` (columns `key`, pass `tag`, `margin_1fps`, `margin_all`, `g0`). `src/gate_passed_clips.json` lists the 319 clip keys that passed. Histogram of the 319 margins, 2-point bins:

| Margin | 0 | 0 to 2 | 2 to 4 | 4 to 6 | 6 to 8 | 8 to 10 | 10 to 12 | 12 to 14 | 14 to 16 | 16 to 18 | 18 to 20 | 20 to 22 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Clips | 30 | 68 | 85 | 55 | 46 | 16 | 8 | 4 | 2 | 3 | 1 | 1 |

### Local measurements

| Measurement | Value |
|---|---|
| Front and rear yaw correlation, real validation video | +0.88, +0.95 |
| Front and rear yaw correlation, generated clips before regeneration | +0.075, +0.028 |
| Side flow speed over plan speed | real 1.021, base clips 0.384, regenerated clips 0.434 |
| Regenerated side and rear clips at or above their base clip | 416 of 416, OneAlign |
| Unsharp mask, 10-clip control | raw OneAlign 65.87 and 65.79 before, 67.54 and 67.84 after. No official A/B test. |

## Reproduce

Reproduction needs the gated challenge data, the pretrained checkpoints, and a Slurm cluster with H100 GPUs. Generation jobs ran on 2 or 4 GPUs for up to 40 minutes each. Regeneration is not bit-exact. Generation runs in bf16 with fixed seeds, but kernel, driver, and library versions can change pixels, which can change which clips pass the gate and so the zip hash.

You need:

- Access to the KITScenes LongTail data. It is gated: accept the terms on the organisers' [Space](https://huggingface.co/spaces/KIT-MRT/KITScenes-LongTail-Challenge).
- The base package, `videos.zip` and `trajectories.jsonl`, with the 416 regenerated side and rear clips. `src/package.py` and `src/package_wave1.py` build it.
- Two Python environments, an `ffmpeg` build, and the checkpoints.
- `src/mms_official.py`: the organisers' MMS code from the Space, saved as is. Only the planning scripts need it.

### Environments

Two Python environments, split because OneAlign's remote code breaks on `transformers` 4.37 or newer. The requirement files pin the key versions: torch, torchvision, diffusers, transformers, accelerate, and decord. [uv](https://docs.astral.sh/uv/) 0.8 or newer installs the CUDA builds of torch with `--torch-backend`.

```bash
export KIT_ROOT=/data/kitscenes-lt   # data, environments, Hugging Face cache, inputs

uv venv "$KIT_ROOT/envs/wan" --python 3.11
uv pip install -p "$KIT_ROOT/envs/wan/bin/python" --torch-backend=cu124 -r src/requirements-wan.txt

uv venv "$KIT_ROOT/envs/qalign" --python 3.10
uv pip install -p "$KIT_ROOT/envs/qalign/bin/python" --torch-backend=cu121 -r src/requirements-qalign.txt
```

- `envs/wan` generates clips and runs RAFT, the flow statistics, the gate, and packaging. Python 3.11 is a suggestion: torch 2.6.0 has wheels for 3.9 to 3.13.
- `envs/qalign` runs OneAlign and needs Python 3.10 with `transformers==4.36.1`. Import `torch` before `decord`.
- Install an `ffmpeg` build with `libx264`, plus `ffprobe`, so that `$KIT_ROOT/envs/ffmpeg/bin/ffmpeg` and `ffprobe` exist. This is not a Python environment, and uv does not provide it.

### Checkpoints

Put them in an offline Hugging Face cache at `$KIT_ROOT/hf`.

| Model | Revision |
|---|---|
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | `b8fff7315c768468a5333511427288870b2e9635` |
| `q-future/one-align` | `dcc603b95aa0ebd82afa696d4a1e20d11fc80ddb` |
| torchvision `raft_large`, default weights | downloaded to `$KIT_ROOT/torch` |

Alpamayo2-Super is needed only to rebuild the trajectories of the base package.

### Environment variables

The scripts read four variables. Export them before you call `sbatch`, because `sbatch` passes the environment to the job.

```bash
export KIT_SRC=$PWD/src              # this repository's src/ folder
export KIT_ROOT=/data/kitscenes-lt   # as above
export KIT_WIN=/data/kit-win         # work dir: fw/ for generation and gate, pkg/ for packages
export KLT_WAVE1=/data/klt_wave1     # holds the base package in pkg_final_416_R3/
```

All scripts run from `src/` and import each other from there.

### Input data

The scripts expect this layout. Nothing in this repository builds the data, the flow files, or the meta files: they are produced from the challenge data and the base package, so build them yourself or take them from the organisers.

| Path | Contents |
|---|---|
| `$KIT_ROOT/data/frames/test_test-00000-of-00001/<sid>/<cam>/` | Past frames, at least 3 per scenario and camera |
| `$KIT_ROOT/data/meta/test_test-00000-of-00001.jsonl` | Test scenario meta |
| `$KLT_WAVE1/pkg_final_416_R3/` | Base package: `videos.zip` and `trajectories.jsonl` |
| `$KIT_ROOT/iter/meta/test_meta.jsonl` | Past trajectory, scenario type, and instruction per scenario |
| `$KIT_ROOT/iter/cal/base_trajectories.jsonl` | Trajectories of the base clips |
| `$KIT_ROOT/iter/flows/test_past_flow.npz`, `test_base_videos_flow.npz` | `flowstats.py` output for the real past and for the base clips |
| `$KIT_ROOT/iter/wave1/gen/H21c_s0/flow.npz`, `H21c_s1/flow.npz` | `flowstats.py` output for the regenerated side and rear clips, seed offsets 0 and 1 |

`src/pick416.json` records which seed offset each of the 416 side and rear clips came from. `flowstats.py` takes a clip folder with `--root`, `--out`, and `--ffmpeg`.

### Run the jobs

Pass your partition and account to every `sbatch` call. Generation jobs need GPUs; gate and build jobs need none. Every `TAGS` value uses `+` as the separator. Jobs that read the output of a previous job use `--dependency=afterok`.

```bash
GPU="-p <gpu-partition> -A <account>"; CPU="-p <cpu-partition> -A <account>"
mkdir -p $KIT_WIN/fw/logs $KIT_WIN/fw/out $KIT_WIN/pkg/logs
cd $KIT_WIN/fw

# 1. First-pass manifests and the 16-clip pilot (2 GPUs), then the gate on the pilot
J1=$(sbatch --parsable $GPU $KIT_SRC/pilot.sbatch)
TAGS=pilot sbatch --parsable --dependency=afterok:$J1 $CPU $KIT_SRC/eval.sbatch

# 2. Split the other 212 clips into 3 chunks (run after J1 has finished), generate them (4 GPUs each), gate all four tags
bash $KIT_SRC/mkfull.sh
J3=$(sbatch --parsable $GPU $KIT_SRC/full.sbatch)
J4=$(TAGS=pilot+full0+full1+full2 sbatch --parsable --dependency=afterok:$J3 $CPU $KIT_SRC/eval.sbatch)

# 3. Second pass: select2.py reads the gate result, then submits w2.sbatch for 232 clips (4 GPUs each)
sbatch --dependency=afterok:$J4 $CPU $KIT_SRC/sel2.sbatch
```

`sel2.sbatch` calls `sbatch` on `w2.sbatch` with no partition or account, so add your flags to that line first. When the `w2` array has finished, gate all 460 clips and build the package:

```bash
TAGS=pilot+full0+full1+full2+w2c0+w2c1+w2c2 sbatch $CPU $KIT_SRC/eval.sbatch   # wait for it to finish

cd $KIT_WIN/pkg
NAME=cand_w12 EVAL=$KIT_WIN/fw/out/eval_pilot_full0_full1_full2_w2c0_w2c1_w2c2.json \
	TAGS=pilot+full0+full1+full2+w2c0+w2c1+w2c2 sbatch $CPU --export=ALL $KIT_SRC/build.sbatch
```

### Check the result

- The last line of `validate.log` reads `2400 videos checked, 0 errors, 0 warnings`.
- The gate keeps 319 clips, each with a margin of 0 or more.
- `trajectories.jsonl` has the sha256 listed [below](#submission-checksums).
- `videos.zip` matches its checksum only if every pixel matches the original run.

To validate a package without a GPU:

```bash
python src/validate.py videos.zip --jsonl trajectories.jsonl --ids test --ffprobe "$(which ffprobe)"
```

### Source files

For publication we removed comments, replaced hardcoded cluster paths with the environment variables above, and moved the few helpers that the planning scripts import into `plan_pick.py` and `emc_score.py`. The Slurm jobs have no account, partition, or QOS lines and write logs to `logs/` under the directory you submit from.

| Stage | File | What it does |
|---|---|---|
| Generation | `fw_gen.py` | Wan 2.2 TI2V-5B generator with the real past locked in 3 latent frames. |
| Generation | `fw_gen.sh` | Runs past-frame preparation, generation, OneAlign scoring, and flow statistics for one manifest on all visible GPUs. |
| Generation | `wave1_gen.py` | Generator for the 416 side and rear clips. |
| Generation | `p4_multiframe.py` | Prepares the 9-frame, 24 fps past from 3 real frames with RAFT. |
| Generation | `wan_common.py`, `cam_warp.py` | Shared helpers: model ID and revision, prompts, plan speed, clip resampling, unsharp mask, camera geometry. |
| Generation | `h20_depth_sdedit.py` | Prompt builder used by `fw_gen.py` and `wave1_gen.py`. |
| Gate | `select_fr.py` | First pass. Finds scenes whose front and rear yaw disagree and picks the camera to regenerate. No labels. Skips Night. |
| Gate | `select2.py` | Second pass. Retries failed clips with a new seed, or regenerates the other camera. |
| Gate | `fw_eval.py` | The never-worse OneAlign gate, plus local diagnostics. The keep decision uses PQ only. |
| Gate | `flowstats.py` | RAFT-large optical-flow summaries for the yaw check. |
| Gate | `mkfull.sh` | Splits the first-pass manifest into 3 chunks. |
| Plan | `planner.py` | Our kinematic planner. Uses only the past. |
| Plan | `alpa_select.py`, `straighten.py` | Selection and straightening over the 8 Alpamayo2-Super samples. Runs no model. |
| Plan | `plan_pick.py`, `mms_track.py` | The expected-MMS pick `l1_pick` with the kinematic plan weighted 1.5, and its weight sweep. |
| Plan | `build_wave1_plan_and_tasks.py` | Builds `plan_frozen.jsonl` and the task list for the side and rear clips. |
| Plan | `mms.py`, `fastmms.py` | Local MMS around the organisers' `mms_official.py`, and a vectorised copy for search loops. |
| Package | `package.py`, `encode.py` | Build the base package and encode the clips. |
| Package | `package_wave1.py` | Swaps the 416 regenerated side and rear clips into the base package. |
| Package | `mkrepl.py`, `build.py` | Build the final package. They replace the kept clips inside the package zip and copy the trajectories unchanged. |
| Local metrics | `pq.py` | Local PQ with OneAlign, at 1 fps or on all frames. |
| Local metrics | `validate.py` | Checks a submission zip and trajectory file against the challenge rules. |
| Local metrics | `emc.py`, `emc_calibrated.py`, `params_allval.json`, `emc_score.py`, `srac_official.py` | Local EMC proxy, its calibration, and the per-scene score. |
| Data | `plan_frozen.jsonl` | Frozen plan, used only to write the text prompts. |
| Data | `pick416.json` | The 416 side and rear clips and the seed offset of each. |
| Data | `T1_patch.jsonl`, `revert_R3_chord.jsonl` | Trajectories after the first-step fix, and after the end-point revert for 7 scenes. The second is the shipped `trajectories.jsonl`. |
| Data | `g0_changed_clips.tsv`, `gate_passed_clips.json` | Gate margins of the 319 passing clips, and their keys. |
| Slurm | `pilot.sbatch` | 2 GPUs, 40 min. `select_fr.py`, then `fw_gen.sh pilot`. |
| Slurm | `full.sbatch`, `w2.sbatch` | 4 GPUs, 40 min, array 0 to 2. `fw_gen.sh` on `full0` to `full2` and `w2c0` to `w2c2`. |
| Slurm | `sel2.sbatch` | CPU, 15 min. `select2.py`, then submits `w2.sbatch`. |
| Slurm | `eval.sbatch` | CPU, 30 min. `fw_eval.py` on `$TAGS`. |
| Slurm | `build.sbatch` | CPU, 30 min. `mkrepl.py`, `build.py`, input hashes, `validate.py`. |
| Env | `requirements-wan.txt`, `requirements-qalign.txt` | Requirements for the generation and OneAlign environments. |

## Submission checksums

The videos are not in this repository. These are the sha256 sums of the uploaded package. To check a downloaded package, save its checksum line next to the file and run `sha256sum -c`.

| File | sha256 |
|---|---|
| `videos.zip`, 2,323,825,278 bytes | `b5d62ba1886107b342ba6cafab66b5f2349c88537c62eeccb52fafeb9d7f44dd` |
| `trajectories.jsonl` | `3d72472969819947b4076d2b99eb2d2c625cc804ef5d859f168556b90a98b319` |

Validation with `validate.py`: `2400 videos checked, 0 errors, 0 warnings`.

We froze the local metric tools during the challenge and checked their hashes before every decision. The published copies have their comments stripped and cluster paths removed, so most hashes differ from the frozen ones. The scoring code is the same. `emc_score.py` holds the score function of the frozen local evaluator, moved into its own file.

| File | Frozen sha256 | Published sha256 |
|---|---|---|
| `src/pq.py` | `3874f63f55dc4387633bfdc7a022da26b35bac7fe3040ce4fc6de51a26218a91` | `c4b69d70eefd5592c98184387c499ad8ed46659f1cc59ba46f6b813ef884100f` |
| `src/validate.py` | `12220d2c18d53396e00b6832fbb84bb7f9d0b62f4cf3b5b152d7d29ec769b358` | `1fe1192f5a94e2010374db4921230957256e4c084c80df5f22c1455ee720328b` |
| `src/emc_calibrated.py` | `914e8aa949d482dd8d629a21937fb63ace44958bebfc2c3709ef906eb91c8536` | `77a259d9571deb304399db37728c208f595eaa4073cd3faa04e919df7391f953` |
| `src/params_allval.json` | `1c3bcb336a863c89b965b93fb19a81b925417e2cc59224a0aaa86dfc9aa577ac` | same |
| `src/emc_score.py` | not frozen as a separate file | `197fff37df3bc473706c27f3df519261ba9524fa7332bbb3841949e58f6d4e61` |

## Presentation

- [presentation/deck.pdf](presentation/deck.pdf) has the 7 slides.
- [presentation/index.html](presentation/index.html) is the live deck. Clone the repository and open it in a browser. Press N for notes and R to restart the GIFs.
- [presentation/script.md](presentation/script.md) is the 3-minute voice-over, 426 words.
- [presentation/CHECK.md](presentation/CHECK.md) maps every number in the deck and script to its source.

## Repository map

```text
assets/          README graphics: the leaderboard screenshot, two GIFs, the pipeline SVG, and the results SVG
presentation/    7-slide deck as HTML and PDF, the 3-minute voice-over script, and its fonts
src/             every script, Slurm job, requirement file, and data file, in one flat folder
```

## Credits

- Video generation: [Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers), pretrained weights as released.
- Picture quality gate: [OneAlign](https://huggingface.co/q-future/one-align).
- Trajectory candidates: Alpamayo2-Super, pretrained, 8 samples per scene.
- Optical flow: RAFT-large from torchvision.
- Challenge, data, and official metric code: the organisers' [KITScenes LongTail Challenge Space](https://huggingface.co/spaces/KIT-MRT/KITScenes-LongTail-Challenge). Apart from the two SRAC classifier functions from the dataset card, which the local EMC proxy needs, this repository does not copy their code. Get the MMS reference implementation from the Space and save it as `src/mms_official.py`.

## Citation

```bibtex
@misc{rucinski2026kitsceneslongtail,
  title  = {Training-free six-camera world modeling for the KITScenes LongTail Challenge},
  author = {Ruci{\'n}ski, Szymon and {Team Sound \& Vision}},
  note   = {2nd place, KITScenes LongTail Challenge, World Modeling track, NeurIPS 2026},
  year   = {2026}
}
```

## License

The code is under the [MIT License](LICENSE). The generated clips come from the challenge data, so check the challenge terms before you reuse them. The model weights keep their own licenses.
