#!/bin/bash
PY=/home1/xyf/.conda/envs/opensp4/bin/python; D=$(dirname "$0"); LG=/home2/xyf/project/OpenSpliceAI/redesign_20261008/logs/round2_rl
i=0
for seed in $(seq 4 20); do
  $PY $D/round2_rl_train.py --fold 0 --seed $seed --systems --gtex 0.5 --tag _sysgtex --gpu $((i % 2)) > $LG/rlbinom_sysgtex_fold0_seed$seed.log 2>&1 &
  i=$((i + 1)); if (( i % 9 == 0 )); then wait; fi
done
wait
