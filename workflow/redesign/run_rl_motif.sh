#!/bin/bash
# motif-grounded model and motif-permuted control on junction-read labels, folds 0-4, seeds 1-2, GPU 0
PY=/home1/xyf/.conda/envs/opensp4/bin/python; D=$(dirname "$0"); LG=/home2/xyf/project/OpenSpliceAI/redesign_20261008/logs/round2_rl
i=0
for seed in 1 2; do for design in motif motif_perm; do for f in 0 1 2 3 4; do
  $PY $D/round2_train.py --design $design --inputs embed --loss mse --train-sites alt --lr 3e-4 --wd 1e-2 --labels usage_reads \
      --fold $f --seed $seed --gpu 0 --tag _rl > $LG/${design}_rl_fold${f}_seed${seed}.log 2>&1 &
  i=$((i + 1)); if (( i % 6 == 0 )); then wait; fi
done; done; done
wait
