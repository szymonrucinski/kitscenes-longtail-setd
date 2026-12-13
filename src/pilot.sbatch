#!/bin/bash
#SBATCH -J win-fw-pilot
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=90G
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out
set -e
FW=${KIT_WIN}/fw; mkdir -p $FW/logs $FW/out
[ -f $FW/out/manifest_pilot.txt ] || ${KIT_ROOT}/envs/wan/bin/python ${KIT_SRC}/select_fr.py $FW/out 16
bash ${KIT_SRC}/fw_gen.sh pilot
