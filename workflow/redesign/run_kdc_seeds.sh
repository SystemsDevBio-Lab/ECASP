#!/bin/bash
PY=/home1/xyf/.conda/envs/opensp4/bin/python; D=$(dirname "$0"); LG=/home2/xyf/project/OpenSpliceAI/redesign_20261008/logs/round2_rl
i=0
for seed in $(seq 3 20); do
  $PY $D/round2_rl_train.py --fold 0 --seed $seed --systems --gtex 0.5 --anchors 0.02 --anchor-mode corr --tag _sysgtex_kdc0.02 --gpu $((i % 2)) > $LG/kdc_0.02_s$seed.log 2>&1 &
  i=$((i + 1)); if (( i % 6 == 0 )); then wait; fi
done
wait
