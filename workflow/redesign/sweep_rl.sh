#!/bin/bash
# Junction-read label sweep, folds 0-4, seed 1, GPU 1 (8 concurrent)
PY=/home1/xyf/.conda/envs/opensp4/bin/python; D=$(dirname "$0"); LG=/home2/xyf/project/OpenSpliceAI/redesign_20261008/logs/round2_rl
COMMON="--loss mse --train-sites alt --lr 3e-4 --wd 1e-2 --labels usage_reads --seed 1 --gpu 1"
jobs=()
for f in 0 1 2 3 4; do
  jobs+=("$PY $D/round2_train.py --design film --inputs embed+structure $COMMON --fold $f --tag _rl_struct")
  jobs+=("$PY $D/round2_train.py --design film --inputs embed+seq $COMMON --fold $f --tag _rl_seq")
  jobs+=("$PY $D/round2_train.py --design film --inputs embed $COMMON --gtex-weight 1 --fold $f --tag _rl_gtex1")
  jobs+=("$PY $D/round2_train.py --design interaction --inputs embed $COMMON --fold $f --tag _rl")
  jobs+=("$PY $D/round2_gtex_train.py --train-on both --fold $f --seed 1 --gpu 1")
  jobs+=("$PY $D/round2_gtex_train.py --train-on embryo --fold $f --seed 1 --gpu 1")
done
i=0
for j in "${jobs[@]}"; do
  name=$(echo "$j" | sed -E 's/.*(round2_[a-z_]+)\.py.*--(design|train-on) ([a-z]+).*--fold ([0-9]).*/\1_\3_fold\4/')_$i
  eval "$j" > $LG/sweep_$name.log 2>&1 &
  i=$((i + 1)); if (( i % 8 == 0 )); then wait; fi
done
wait
