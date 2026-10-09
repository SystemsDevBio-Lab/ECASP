#!/bin/bash
# fold-0 FiLM on junction-read labels, seeds 3-20 (tag rl), 6 concurrent per GPU
PY=/home1/xyf/.conda/envs/opensp4/bin/python; D=$(dirname "$0"); LG=/home2/xyf/project/OpenSpliceAI/redesign_20261008/logs/round2_rl
i=0
for seed in $(seq 3 20); do
  $PY $D/round2_train.py --design film --inputs embed --loss mse --train-sites alt --lr 3e-4 --wd 1e-2 --labels usage_reads \
      --fold 0 --seed $seed --gpu $((i % 2)) --tag _rl > $LG/film_rl_fold0_seed$seed.log 2>&1 &
  i=$((i + 1)); if (( i % 12 == 0 )); then wait; fi
done
wait
