#!/bin/bash
# Submit one Mix25 ladder SFT run for marin-logbooks#125.
# Usage: m25_run.sh <recipe-id> <width> <steps> <seed> [launcher flags...]
# Run from the research worktree root. Env: CLUSTER (default cw-us-east-02a), PRIORITY (default interactive).
set -u
rid=$1 w=$2 n=$3 s=$4; shift 4
B=s3://marin-us-east-08a/marin/grug
case $w in
  512) ckpt=$B/hinted-lce25-d512-ctx65k/2026.12.01/checkpoints/step-5267 ;;
  768) ckpt=$B/hinted-lce25-d768-ctx65k/2026.12.01/checkpoints/step-15303 ;;
  1024) ckpt=$B/hinted-lce25-d1024-ctx65k/2026.12.01/checkpoints/step-40941 ;;
  1536) ckpt=$B/hinted-lce25-d1536-ctx65k/2026.12.01/checkpoints/step-121631 ;;
  *) echo "unknown width $w"; exit 1 ;;
esac
VERSION=${VERSION:-2026.12.11.1}
name="lf125-$rid-d$w-u$n-s$s"
unset IRIS_USER CW_KEY_ID CW_KEY_SECRET AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY MARIN_PREFIX
args=(--run-id "$name" --size "d$w" --initialize-from-checkpoint "$ckpt" --steps "$n" --data-seed "$s"
  --wandb-project ladder-forecast-125 --version "$VERSION" "$@")
# Layouts that trained in #119 and #122: d768 on 1 node, d1536 on 4 nodes with context axis 4.
[ "$w" = 768 ] && args+=(--nodes 1)
[ "$w" = 1536 ] && args+=(--nodes 4 --context-axis-size 4)
cluster=${CLUSTER:-cw-us-east-02a}
extra=()
[ "$cluster" != cw-us-east-02a ] && extra+=(-e MARIN_PREFIX s3://marin-us-east-02a/marin)
uv run iris --cluster=marin job run --no-wait --target-cluster "$cluster" --priority "${PRIORITY:-interactive}" \
  --cpu 1 --memory 3g --max-retries 3 -e WANDB_MODE disabled ${extra[@]+"${extra[@]}"} \
  -e XLA_FLAGS --xla_gpu_per_fusion_autotune_cache_dir=/cache/xla/local-autotune \
  --tracking-category sft --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/125 \
  --description "Mix25 ladder SFT for the ladder-forecast study: recipe $rid, d$w, $n updates, data seed $s" \
  --job-name "$name" -- python -m experiments.grug.moe_hero_ep.launch_h100_ladder_sft "${args[@]}" --run 2>&1 \
  | grep -E "Job submitted|rror|submitted" | tail -2
