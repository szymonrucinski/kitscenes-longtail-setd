# Rebuild Set-D

This guide rebuilds the Set-D package from the Set-C package. It assumes a Slurm cluster with H100 GPUs. Each generation job used 4 H100 GPUs for up to 40 minutes.

Regeneration is not bit-exact. Generation runs in bf16 with fixed seeds, but kernel, driver, and library versions can change pixels. Different pixels can change which clips pass the gate, and that changes the zip hash.

## Before you start

You need:

- Access to the KITScenes LongTail challenge data. The data is gated. Accept the terms on the organisers' [Space](https://huggingface.co/spaces/KIT-MRT/KITScenes-LongTail-Challenge).
- The Set-C package, `videos.zip` and `trajectories.jsonl`. The checksums are in [setc_SHA256SUMS.txt](setc_SHA256SUMS.txt).
- Three Python environments and the checkpoints below.

## 1. Create the environments

1. Create the generation environment from [src/requirements-wan.txt](../src/requirements-wan.txt). It also runs RAFT and the flow statistics.
2. Create the OneAlign environment from [src/requirements-qalign.txt](../src/requirements-qalign.txt) with Python 3.10. OneAlign's remote code breaks on `transformers` 4.37 or newer. Import `torch` before `decord`.
3. Install an `ffmpeg` build with `libx264` and `ffprobe`.

The scripts expect the environments at `$KIT_ROOT/envs/wan`, `$KIT_ROOT/envs/qalign`, and `$KIT_ROOT/envs/ffmpeg`.

## 2. Download the checkpoints

Put them in an offline Hugging Face cache at `$KIT_ROOT/hf`.

| Model | Revision |
|---|---|
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | `b8fff7315c768468a5333511427288870b2e9635` |
| `q-future/one-align` | `dcc603b95aa0ebd82afa696d4a1e20d11fc80ddb` |
| torchvision `raft_large`, default weights | downloaded to `$KIT_ROOT/torch` |

Alpamayo2-Super is needed only to rebuild the Set-C trajectories. Set-D reuses them.

## 3. Set the roots

The scripts read four variables. Export them before you call `sbatch`, because `sbatch` passes the environment to the job.

```bash
export KIT_SRC=$PWD/src              # this repository's src/ folder
export KIT_ROOT=/data/kitscenes-lt   # challenge data, environments, Hugging Face cache, inputs
export KIT_WIN=/data/kit-win         # Set-D work dir: fw/ for generation and gate, pkg/ for packages
export KLT_WAVE1=/data/klt_wave1     # holds the Set-C package in pkg_final_416_R3/
```

All scripts run from `src/` and import each other from there. Nothing needs to be copied or rewritten.

## 4. Add the inputs

Put these files in place before the first job:

| Path | Contents |
|---|---|
| `$KIT_ROOT/data` | Challenge data |
| `$KLT_WAVE1/pkg_final_416_R3/` | Set-C `videos.zip` and `trajectories.jsonl` |
| `$KIT_ROOT/iter/meta/test_meta.jsonl` | Test meta: past trajectory, scenario type, and instruction per scenario |
| `$KIT_ROOT/iter/cal/s1b_trajectories.jsonl` | S1b trajectories |
| `$KIT_ROOT/iter/flows/test_past_flow.npz`, `test_s1b_videos_flow.npz` | `flowstats.py` output for the real past and the S1b clips |
| `$KIT_ROOT/iter/wave1/gen/H21c_s0/flow.npz`, `H21c_s1/flow.npz` | `flowstats.py` output for the Set-C wave clips, seed offsets 0 and 1 |
| `src/mms_official.py` | The organisers' MMS code from the Space, saved as is. Only the planning scripts need it. |

[src/setc_pick416.json](../src/setc_pick416.json) records which seed offset each of the 416 Set-C wave clips came from.

## 5. Run the jobs

Pass your partition and account to every `sbatch` call. Generation jobs need 4 GPUs. Gate and build jobs need none.

1. Build the Wave 1 manifests and run the 16-clip pilot:

	```bash
	mkdir -p $KIT_WIN/fw/logs $KIT_WIN/fw/out $KIT_WIN/pkg/logs
	cd $KIT_WIN/fw
	sbatch -p <gpu-partition> -A <account> $KIT_SRC/pilot.sbatch
	```

2. Score the pilot with the gate:

	```bash
	TAGS=pilot sbatch -p <cpu-partition> -A <account> $KIT_SRC/eval.sbatch
	```

3. Split the other 212 clips into 3 chunks and generate them:

	```bash
	bash $KIT_SRC/mkfull.sh
	sbatch -p <gpu-partition> -A <account> $KIT_SRC/full.sbatch
	TAGS=pilot,full0,full1,full2 sbatch -p <cpu-partition> -A <account> $KIT_SRC/eval.sbatch
	```

4. Build the Wave 2 manifest. `sel2.sbatch` then submits `w2.sbatch` for the 232 Wave 2 clips:

	```bash
	sbatch -p <cpu-partition> -A <account> $KIT_SRC/sel2.sbatch
	```

	`sel2.sbatch` submits `w2.sbatch` with no partition or account. Add your flags to that line first.

5. Gate all 460 clips:

	```bash
	TAGS=pilot,full0,full1,full2,w2c0,w2c1,w2c2 sbatch -p <cpu-partition> -A <account> $KIT_SRC/eval.sbatch
	```

6. Build the package:

	```bash
	cd $KIT_WIN/pkg
	NAME=cand_w12 EVAL=$KIT_WIN/fw/out/eval_pilot_full0_full1_full2_w2c0_w2c1_w2c2.json \
		TAGS=pilot+full0+full1+full2+w2c0+w2c1+w2c2 sbatch -p <cpu-partition> -A <account> --export=ALL $KIT_SRC/build.sbatch
	```

## 6. Check the result

- `validate.log` reads `2400 videos checked, 0 errors, 0 warnings`.
- The gate keeps 319 clips, each with a margin of 0 or more.
- `trajectories.jsonl` has sha256 `3d72472969819947b4076d2b99eb2d2c625cc804ef5d859f168556b90a98b319`.
- `videos.zip` has sha256 `b5d62ba1886107b342ba6cafab66b5f2349c88537c62eeccb52fafeb9d7f44dd` only if every pixel matches the original run.

To validate a package without a GPU, run:

```bash
python src/validate.py videos.zip --jsonl trajectories.jsonl --ids test --ffprobe "$(which ffprobe)"
```

## What is in src

These are the scripts that built Set-D and its inputs. For publication we removed comments, replaced hardcoded cluster paths with the environment variables of step 3, and moved the few helpers that the planning scripts import from larger research scripts into `plan_pick.py` and `emc_score.py`. The Slurm jobs have no account, partition, or QOS lines, and they write logs to `logs/` under the directory you submit from.

| Stage | File | What it does |
|---|---|---|
| Generation | `fw_gen.py` | Set-D generator. Wan 2.2 TI2V-5B with the real past locked in 3 latent frames. |
| Generation | `fw_gen.sh` | Runs past-frame preparation, generation, OneAlign scoring, and flow statistics for one manifest on all visible GPUs. |
| Generation | `wave1_gen.py` | Set-C generator for the 416 side and rear clips. |
| Generation | `p4_multiframe.py` | Prepares the 9-frame, 24 fps past from 3 real frames with RAFT. |
| Generation | `wan_common.py`, `cam_warp.py` | Shared helpers: model ID and revision, prompts, plan speed, clip resampling, unsharp mask, camera geometry. |
| Generation | `h20_depth_sdedit.py` | Prompt builder used by `fw_gen.py` and `wave1_gen.py`. |
| Gate | `select_fr.py` | Wave 1. Finds scenes whose front and rear yaw disagree and picks the camera to regenerate. No labels. Skips Night. |
| Gate | `select2.py` | Wave 2. Retries failed clips with a new seed, or regenerates the other camera. |
| Gate | `fw_eval.py` | The never-worse OneAlign gate, plus local diagnostics. The keep decision uses PQ only. |
| Gate | `flowstats.py` | RAFT-large optical-flow summaries for the yaw check. |
| Gate | `mkfull.sh` | Splits the Wave 1 manifest into 3 chunks. |
| Plan | `planner.py` | Our kinematic planner. Uses only the past. |
| Plan | `alpa_select.py`, `setb.py` | Selection and straightening over the 8 Alpamayo2-Super samples. Runs no model. |
| Plan | `mms_track.py`, `plan_pick.py` | The expected-MMS pick, `l1_pick`, with the kinematic plan weighted 1.5. |
| Plan | `build_wave1_plan_and_tasks.py` | Builds `plan_frozen.jsonl` and the Set-C task list. |
| Plan | `mms.py`, `fastmms.py` | Local MMS around the organisers' `mms_official.py`, and a vectorised copy for search loops. |
| Package | `package.py`, `encode.py` | Build S1b and encode the clips. |
| Package | `package_wave1.py` | Builds Set-C from S1b and the 416 regenerated clips. |
| Package | `mkrepl.py`, `build.py` | Build Set-D. They replace the kept clips inside the Set-C zip and copy the trajectories unchanged. |
| Local metrics | `pq.py` | Local PQ with OneAlign, at 1 fps or on all frames. |
| Local metrics | `validate.py` | Checks a submission zip and trajectory file against the challenge rules. |
| Local metrics | `emc.py`, `emc_calibrated.py`, `params_allval.json`, `emc_score.py`, `srac_official.py` | Local EMC proxy, its calibration, and the per-scene score. |
| Data | `plan_frozen.jsonl` | Frozen plan, used only to write the text prompts. |
| Data | `setc_pick416.json` | The 416 Set-C wave clips and the seed offset of each. |
| Data | `T1_patch.jsonl` | Trajectories after the T1 first-step fix. |
| Data | `revert_R3_chord.jsonl` | T1 plus R3. This is the shipped `trajectories.jsonl` of Set-C and Set-D. |
| Slurm | `pilot.sbatch` | 2 GPUs, 40 min. `select_fr.py`, then `fw_gen.sh pilot`. |
| Slurm | `full.sbatch`, `w2.sbatch` | 4 GPUs, 40 min, array 0 to 2. `fw_gen.sh` on `full0` to `full2` and `w2c0` to `w2c2`. |
| Slurm | `sel2.sbatch` | CPU, 15 min. `select2.py`, then submits `w2.sbatch`. |
| Slurm | `eval.sbatch` | CPU, 30 min. `fw_eval.py` on `$TAGS`. |
| Slurm | `build.sbatch` | CPU, 30 min. `mkrepl.py`, `build.py`, input hashes, `validate.py`. |
| Env | `requirements-wan.txt`, `requirements-qalign.txt` | Pinned packages for the generation and OneAlign environments. |

## Submission records

The videos are not in this repository. These files in `docs/` describe the two uploaded packages.

| File | Contents |
|---|---|
| [setd_SHA256SUMS.txt](setd_SHA256SUMS.txt) | sha256 of the Set-D `videos.zip` and `trajectories.jsonl` |
| [setd_changed_clips.json](setd_changed_clips.json) | The 319 clip keys that passed the gate, as `scenario/camera` |
| [g0_changed_clips.tsv](g0_changed_clips.tsv) | Gate margins of the same 319 clips: `key`, wave `tag`, `margin_1fps`, `margin_all`, and `g0` |
| [setd_validate.log](setd_validate.log) | Output of `validate.py` on the Set-D package |
| [setc_SHA256SUMS.txt](setc_SHA256SUMS.txt) | sha256 of the Set-C `videos.zip`, `trajectories.jsonl`, and `manifest.json` |
| [setc_manifest.json](setc_manifest.json) | The 416 clips that Set-C regenerated, and the source of its trajectories |

`setc_manifest.json` differs from the uploaded copy in three fields. `clip_list` and `trajectories_from` now point to files in `src/`, and `built_by` names the script, so its sha256 no longer matches `setc_SHA256SUMS.txt`. To check a downloaded package, put it next to the checksum file and run `sha256sum -c setd_SHA256SUMS.txt`.

## Local metric hashes

We froze the local metric tools during the challenge and checked their hashes before every decision. The published copies have no comments and read paths from the environment, so most hashes differ from the frozen ones. The scoring code is the same. `emc_score.py` holds the score function of the frozen local evaluator, moved into its own file.

| File | Frozen sha256 | Published sha256 |
|---|---|---|
| `src/pq.py` | `3874f63f55dc4387633bfdc7a022da26b35bac7fe3040ce4fc6de51a26218a91` | `c4b69d70eefd5592c98184387c499ad8ed46659f1cc59ba46f6b813ef884100f` |
| `src/validate.py` | `12220d2c18d53396e00b6832fbb84bb7f9d0b62f4cf3b5b152d7d29ec769b358` | `1fe1192f5a94e2010374db4921230957256e4c084c80df5f22c1455ee720328b` |
| `src/emc_calibrated.py` | `914e8aa949d482dd8d629a21937fb63ace44958bebfc2c3709ef906eb91c8536` | `77a259d9571deb304399db37728c208f595eaa4073cd3faa04e919df7391f953` |
| `src/params_allval.json` | `1c3bcb336a863c89b965b93fb19a81b925417e2cc59224a0aaa86dfc9aa577ac` | same |
| `src/emc_score.py` | not frozen as a separate file | `197fff37df3bc473706c27f3df519261ba9524fa7332bbb3841949e58f6d4e61` |

During selection `fw_eval.py` read the flow of the clip that ships, where the frozen evaluator read the flow of the first candidate. The scoring math is the same.

