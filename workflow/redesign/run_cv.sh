#!/bin/bash
# Five-fold CV for one round-2 design: bash run_cv.sh <design> <inputs> <gpu> <tag> [seeds...] [-- extra args]
set -euo pipefail
design=$1; inputs=$2; gpu=$3; tag=$4; shift 4
seeds=(); while [[ $# -gt 0 && "$1" != "--" ]]; do seeds+=("$1"); shift; done; [[ "${1:-}" == "--" ]] && shift
LG=/home2/xyf/project/OpenSpliceAI/redesign_20261008/logs/round2_cv; mkdir -p $LG
for seed in "${seeds[@]:-1}"; do for f in 0 1 2 3 4; do
  /home1/xyf/.conda/envs/opensp4/bin/python "$(dirname "$0")/round2_train.py" --design $design --inputs $inputs --fold $f --seed $seed \
    --gpu $gpu --lr 3e-4 --wd 1e-2 --tag "_$tag" "$@" > $LG/${design}_${inputs}_${tag}_fold${f}_seed${seed}.log 2>&1
done; done
