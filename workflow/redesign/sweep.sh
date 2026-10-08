#!/bin/bash
# run a list of CV configurations, N_PAR at a time per GPU: each line "tag|design|inputs|seeds|extra args"
LIST=$1; GPU=$2; N_PAR=${3:-3}
while IFS='|' read -r tag design inputs seeds extra; do
  [[ -z "$tag" || "$tag" == \#* ]] && continue
  bash "$(dirname "$0")/run_cv.sh" $design $inputs $GPU $tag $seeds -- $extra &
  while (( $(jobs -rp | wc -l) >= N_PAR )); do sleep 2; done
done < "$LIST"
wait
