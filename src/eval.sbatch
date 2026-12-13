#!/bin/bash
#SBATCH -J win-fw-eval
#SBATCH --gres=gpu:0
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
${KIT_ROOT}/envs/wan/bin/python ${KIT_SRC}/fw_eval.py $TAGS
