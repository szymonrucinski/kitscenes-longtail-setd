#!/bin/bash
#SBATCH -J win-fw-full
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=180G
#SBATCH -t 00:40:00
#SBATCH --array=0-2
#SBATCH -o logs/%x-%A_%a.out
set -e
bash ${KIT_SRC}/fw_gen.sh full${SLURM_ARRAY_TASK_ID}
