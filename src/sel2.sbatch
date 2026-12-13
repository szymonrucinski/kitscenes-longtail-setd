#!/bin/bash
#SBATCH -J win-sel2
#SBATCH --gres=gpu:0
#SBATCH -c 6
#SBATCH --mem=30G
#SBATCH -t 00:15:00
#SBATCH -o logs/%x-%j.out
${KIT_ROOT}/envs/wan/bin/python ${KIT_SRC}/select2.py && sbatch ${KIT_SRC}/w2.sbatch
