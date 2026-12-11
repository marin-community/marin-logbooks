#!/bin/bash
# Submit one Mix25 "tenth" SFT LR-sweep run: 10% of the rung's SFT budget, 10% replay (canonical Mochi SFT, #13055).
# Usage: m25t_run.sh <width> <multiplier>   (env: CLUSTER, PRIORITY, JOBSUFFIX)
set -u
cd ./mix25-wt
w=$1 m=$2
declare -A CKPT=(
  [512]=s3://marin-us-east-08a/marin/grug/hinted-lce25-d512-ctx65k/2026.12.01/checkpoints/step-5267
  [768]=s3://marin-us-east-08a/marin/grug/hinted-lce25-d768-ctx65k/2026.12.01/checkpoints/step-15303
  [1024]=s3://marin-us-east-08a/marin/grug/hinted-lce25-d1024-ctx65k/2026.12.01/checkpoints/step-40941
  [1536]=s3://marin-us-east-08a/marin/grug/hinted-lce25-d1536-ctx65k/2026.12.01/checkpoints/step-121631
)
declare -A STEPS=([512]=9 [768]=27 [1024]=73 [1536]=215)
VERSION=2026.12.10.1
# Iris now rejects credentials passed as env vars, and this branch's client cannot forward secrets to child jobs,
# so these short runs log no W&B curves.
unset IRIS_USER CW_KEY_ID CW_KEY_SECRET AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY MARIN_PREFIX
args=(--run-id "mix25-sft10-d$w-lr${m}x" --size "d$w" --initialize-from-checkpoint "${CKPT[$w]}" --lr-multiplier "$m"
  --steps "${STEPS[$w]}" --replay-fraction 0.10 --wandb-project mix25-sft-lr-sweep --version "$VERSION")
# Layouts that trained in the first sweep: d768 on 1 node, d1536 on 4 nodes with context axis 4.
[ "$w" = 768 ] && args+=(--nodes 1)
[ "$w" = 1536 ] && args+=(--nodes 4 --context-axis-size 4)
cluster=${CLUSTER:-cw-rno2a}
extra=()
[ "$cluster" != cw-us-east-02a ] && extra+=(-e MARIN_PREFIX s3://marin-us-east-02a/marin)
iris job run --no-wait --target-cluster "$cluster" --priority ${PRIORITY:-production} \
  --cpu 1 --memory 3g --max-retries 3 -e WANDB_MODE disabled "${extra[@]}" \
  -e XLA_FLAGS --xla_gpu_per_fusion_autotune_cache_dir=/cache/xla/local-autotune \
  --job-name "m25t-d$w-lr${m}x${JOBSUFFIX:-}" -- python -m experiments.grug.moe_hero_ep.launch_h100_ladder_sft "${args[@]}" --run 2>&1 \
  | grep -E "Job submitted|rror" | tail -2
