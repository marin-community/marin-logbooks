#!/bin/bash
# Snowflake runs for #125 that need no new launcher code: S10 (Adam banks, 10% replay, fresh optimizer, clip 1.0) at
# 0.5x, 1x and 2x the short tier, and S13 (the same recipe at the long tier, 3.3x), on d512 and d768, three data seeds.
# Learning rate is 0.362% of each rung's peak pretraining rate. Seeds 0 and 1 run on cw-us-east-02a, seed 2 on cw-rno2a.
cd "$(dirname "$0")/../../.."
run() {  # recipe width steps seed lr
  local cluster=cw-us-east-02a; [ "$4" = 2 ] && cluster=cw-rno2a
  CLUSTER=$cluster bash logbooks/125-ladder-forecast/analysis/sf_run.sh "lf125-$1-d$2-u$3-s$4" "$2" "$3" "$4" \
    --recipe cold-bank-adam --learning-rate "$5" --tag="-lf125-$1-u$3"
}
for s in 0 1 2; do
  for n in 15 30 60; do run s10 512 $n $s 1.92e-5; done
  for n in 44 87 175; do run s10 768 $n $s 1.19e-5; done
  run s13 512 100 $s 1.92e-5
  run s13 768 290 $s 1.19e-5
done
