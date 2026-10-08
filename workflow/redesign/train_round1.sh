#!/bin/bash
# Round 1 of the ECASP redesign (ECASP_IMPROVEMENT_PLAN_zh.md, items 7-8): train the sequence-only base model from
# scratch on the control labels (GENCODE only) and the treatment labels (GENCODE plus our long-read transcripts),
# one seed each during development (more seeds only for the final confirmation), same recipe as the original
# reference model.
#
# The training code runs on the first visible GPU and sets the batch size to 6 x (number of visible GPUs) for the
# 10,000-nt model. The original reference model was trained with both GPUs visible, i.e. batch 12 on one GPU. To keep
# that recipe while training two models at once, each job sees both GPUs but in a different order, so the two jobs
# run on different physical GPUs and both use batch 12.
#
# Usage: bash train_round1.sh            (seed 1; SEEDS="1 2 3" bash train_round1.sh for the final confirmation)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE=/home2/xyf/project/OpenSpliceAI/redesign_20261008
PY=/home1/xyf/.conda/envs/opensp4/bin/python
SEEDS="${SEEDS:-1}"

run_arm() {  # arm seed gpu_order
  local arm=$1 seed=$2 order=$3
  CUDA_VISIBLE_DEVICES=$order OMP_NUM_THREADS=8 "$PY" -m ecasp train \
    --train-dataset "$BASE/datasets/$arm/dataset_train.h5" \
    --test-dataset "$BASE/datasets/$arm/dataset_test.h5" \
    --output-dir "$BASE/models/" --project-name "round1_${arm}" --exp-num "seed${seed}" \
    --flanking-size 10000 --random-seed "$seed" --model SpliceAI \
    --loss focal_loss --focal-alpha 0.2 1.0 1.0 --focal-gamma 2.0 \
    --lr 1e-4 --scheduler CosineAnnealingWarmRestarts --cosine-t0 7 --epochs 10 \
    > "$BASE/logs/train_round1_${arm}_seed${seed}.log" 2>&1
}

cd "$REPO"
mkdir -p "$BASE/models" "$BASE/logs"
for seed in $SEEDS; do
  if (( seed % 2 )); then a="0,1"; b="1,0"; else a="1,0"; b="0,1"; fi
  echo "$(date '+%F %T') seed $seed: control on GPU order $a, treatment on GPU order $b"
  run_arm control "$seed" "$a" &
  p1=$!
  run_arm treatment "$seed" "$b" &
  p2=$!
  wait $p1; wait $p2
  echo "$(date '+%F %T') seed $seed done"
done
