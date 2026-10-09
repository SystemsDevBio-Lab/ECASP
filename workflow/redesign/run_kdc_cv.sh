#!/bin/bash
# anchored (w 0.02, corr) and unanchored binomial models with systems + GTEx: folds 1-4 x seeds 1-3 (fold 0 seeds exist)
PY=/home1/xyf/.conda/envs/opensp4/bin/python; D=$(dirname "$0"); LG=/home2/xyf/project/OpenSpliceAI/redesign_20261008/logs/round2_rl
i=0
for seed in 1 2 3; do for f in 1 2 3 4; do
  $PY $D/round2_rl_train.py --fold $f --seed $seed --systems --gtex 0.5 --anchors 0.02 --anchor-mode corr --tag _sysgtex_kdc0.02 --gpu $((i % 2)) > $LG/kdc_cv_f${f}_s$seed.log 2>&1 &
  $PY $D/round2_rl_train.py --fold $f --seed $seed --systems --gtex 0.5 --tag _sysgtex_kdeval --gpu $(((i + 1) % 2)) > $LG/kd0_cv_f${f}_s$seed.log 2>&1 &
  i=$((i + 2)); if (( i % 8 == 0 )); then wait; fi
done; done
$PY $D/round2_rl_train.py --fold 0 --seed 3 --systems --gtex 0.5 --tag _sysgtex_kdeval --gpu 0 > $LG/kd0_cv_f0_s3.log 2>&1
wait
