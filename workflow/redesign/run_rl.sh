#!/bin/bash
# Round-2 CV on junction-read labels: bash run_rl.sh <tag> <seeds...> ; designs film, offset, identity; folds 0-4
set -u
tag=$1; shift; seeds=("$@")
LG=/home2/xyf/project/OpenSpliceAI/redesign_20261008/logs/round2_rl; mkdir -p $LG
PY=/home1/xyf/.conda/envs/opensp4/bin/python; D=$(dirname "$0")
jobs=()
for seed in "${seeds[@]}"; do for design in film offset identity; do for f in 0 1 2 3 4; do jobs+=("$design $f $seed"); done; done; done
i=0
for j in "${jobs[@]}"; do
  set -- $j; gpu=$((i % 2))
  $PY $D/round2_train.py --design $1 --inputs embed --loss mse --train-sites alt --lr 3e-4 --wd 1e-2 --labels usage_reads \
      --fold $2 --seed $3 --gpu $gpu --tag "_$tag" > $LG/$1_${tag}_fold$2_seed$3.log 2>&1 &
  i=$((i + 1))
  if (( i % 8 == 0 )); then wait; fi
done
wait
