#!/bin/bash
#SBATCH -J win-build
#SBATCH --gres=gpu:0
#SBATCH -c 8
#SBATCH --mem=20G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
R=${KIT_ROOT}; O=${KIT_WIN}/pkg/$NAME
mkdir -p $O; ${KIT_ROOT}/envs/wan/bin/python ${KIT_SRC}/mkrepl.py $EVAL $TAGS $O/repl.json; ${KIT_ROOT}/envs/wan/bin/python ${KIT_SRC}/build.py $O/repl.json $O
sha256sum ${KIT_SRC}/emc_calibrated.py ${KIT_SRC}/emc_score.py ${KIT_SRC}/params_allval.json ${KIT_SRC}/pq.py ${KIT_SRC}/validate.py ${KIT_ROOT}/iter/meta/test_meta.jsonl ${KIT_ROOT}/iter/flows/test_past_flow.npz ${KIT_ROOT}/iter/flows/test_base_videos_flow.npz > $O/frozen_sha256.txt
cd $O && ${KIT_ROOT}/envs/wan/bin/python ${KIT_SRC}/validate.py videos.zip --jsonl trajectories.jsonl --ids test --ffprobe $R/envs/ffmpeg/bin/ffprobe 2>&1 | tee validate.log | tail -5
