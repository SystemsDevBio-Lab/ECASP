#!/bin/bash
# Binomial junction-label trainer: 5 folds x seeds 1-3 for film (base, systems, systems+GTEx) and offset (systems)
PY=/home1/xyf/.conda/envs/opensp4/bin/python; D=$(dirname "$0"); LG=/home2/xyf/project/OpenSpliceAI/redesign_20261008/logs/round2_rl
jobs=()
for seed in 1 2 3; do for f in 0 1 2 3 4; do
  jobs+=("--fold $f --seed $seed --tag _base")
  jobs+=("--fold $f --seed $seed --systems --tag _sys")
  jobs+=("--fold $f --seed $seed --systems --gtex 0.5 --tag _sysgtex")
  jobs+=("--fold $f --seed $seed --design offset --systems --tag _sys")
done; done
i=0
for j in "${jobs[@]}"; do
  $PY $D/round2_rl_train.py $j --gpu $((i % 2)) > $LG/rlbinom_$(echo $j | tr ' ' '_' | tr -d '-').log 2>&1 &
  i=$((i + 1)); if (( i % 12 == 0 )); then wait; fi
done
wait
