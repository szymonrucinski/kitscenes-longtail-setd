#!/bin/bash
set -euo pipefail
TAG=$1; R=${KIT_ROOT}; export HF_HOME=$R/hf TORCH_HOME=$R/torch HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; FW=${KIT_WIN}/fw; S=${KIT_SRC}
WAN_PY=$R/envs/wan/bin/python; QA_PY=$R/envs/qalign/bin/python; FF=$R/envs/ffmpeg/bin/ffmpeg
IFS="," read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0}"; N=${#G[@]}; echo "=== $TAG ${N} GPUs $(date -Iseconds)"
P=(); for ((g=0; g<N; g++)); do CUDA_VISIBLE_DEVICES=${G[$g]} $WAN_PY $S/p4_multiframe.py prep_past24 --data $R/data --split test --tasks $FW/out/tasks_$TAG.txt --past24-dir $FW/past24 --t-past 9 --height 576 --width 896 --shard $g --nshard $N > $FW/logs/prep_${TAG}_$g.log 2>&1 & P+=($!); done; for p in "${P[@]}"; do wait $p; done
echo "=== prep done $(date -Iseconds)"; rm -f $FW/.lock_$TAG
P=(); for ((g=0; g<N; g++)); do CUDA_VISIBLE_DEVICES=${G[$g]} $WAN_PY $S/fw_gen.py --data $R/data --split test --manifest $FW/out/manifest_$TAG.txt --past24-dir $FW/past24 --plan-frozen $S/plan_frozen.jsonl --out $FW/gen_$TAG --ffmpeg $FF --lock-file $FW/.lock_$TAG --shard $g --nshard $N > $FW/logs/gen_${TAG}_$g.log 2>&1 & P+=($!); done; for p in "${P[@]}"; do wait $p; done
echo "=== gen done $(date -Iseconds) $(find $FW/gen_$TAG -name '*.mp4' -size +10k | wc -l) clips"
Q=(); mkdir -p $FW/ref_$TAG; while read s c; do mkdir -p $FW/ref_$TAG/$s; unzip -o -q -p ${KLT_WAVE1}/pkg_final_416_R3/videos.zip $s/$c.mp4 > $FW/ref_$TAG/$s/$c.mp4; done < $FW/out/tasks_$TAG.txt
D=$FW/gen_$TAG/FR_s0
( CUDA_VISIBLE_DEVICES=${G[0]} $QA_PY $S/pq.py score --root $D --out $FW/out/pq_${TAG}_gen_1fps.jsonl --sampling 1fps > $FW/logs/pq1_$TAG.log 2>&1; CUDA_VISIBLE_DEVICES=${G[0]} $QA_PY $S/pq.py score --root $FW/ref_$TAG --out $FW/out/pq_${TAG}_ref_1fps.jsonl --sampling 1fps >> $FW/logs/pq1_$TAG.log 2>&1 ) & Q+=($!)
( sleep 20; CUDA_VISIBLE_DEVICES=${G[$((1 % N))]} $QA_PY $S/pq.py score --root $D --out $FW/out/pq_${TAG}_gen_all.jsonl --sampling all > $FW/logs/pqa_$TAG.log 2>&1; CUDA_VISIBLE_DEVICES=${G[$((1 % N))]} $QA_PY $S/pq.py score --root $FW/ref_$TAG --out $FW/out/pq_${TAG}_ref_all.jsonl --sampling all >> $FW/logs/pqa_$TAG.log 2>&1 ) & Q+=($!)
( sleep 40; CUDA_VISIBLE_DEVICES=${G[$((2 % N))]} $WAN_PY $S/flowstats.py --root $D --out $FW/out/flow_$TAG.npz --ffmpeg $FF > $FW/logs/flow_$TAG.log 2>&1 ) & Q+=($!)
for p in "${Q[@]}"; do wait $p; done; echo "=== $TAG ALL DONE $(date -Iseconds)"
