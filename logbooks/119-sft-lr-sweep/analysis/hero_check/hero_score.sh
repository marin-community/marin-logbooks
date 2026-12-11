#!/bin/bash
# Score one Mochi hero checkpoint on the held-out (validation-split) SFT and replay sets, dropless, on 1 GB200 rack.
# Usage: hero_score.sh <label> <checkpoint> [--submit] [extra launcher args...]   e.g. --expert-placement scratch_herov/placement.json
set -u
cd /home/exedev/.claude/jobs/b94ca210/tmp/hero-wt
label=$1 ckpt=$2 mode=${3:-}; shift 3 2>/dev/null || shift $#
ROOT=s3://marin-us-east-08a/tmp/ttl=30d/sft-val-mochi-lr119
export USER=dml LOGNAME=dml
unset IRIS_USER CW_KEY_ID CW_KEY_SECRET AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY MARIN_PREFIX
args=(--run-id "sftval119-mochi-$label" --initialize-from-checkpoint "$ckpt" --muon-lr 2e-5 --adam-lr 2e-5 --max-grad-norm none
  --data-config scratch_herov/data_config.json --train-weights scratch_herov/train_weights.json --num-updates 150
  --no-special-token-reseed --version 2026.12.10 --dp-racks 1 --capacity-factor 1.625 --eval-only-output "$ROOT/$label/heldout-scores.json" "$@")
if [ "$mode" != --submit ]; then
  . /home/exedev/.claude/jobs/b94ca210/tmp/creds_iris.sh
  MARIN_PREFIX=$ROOT/marin timeout 900 uv run python -m experiments.grug.moe_hero_ep.launch_hero_sft "${args[@]}" 2>&1 | tail -25
  exit
fi
/home/exedev/.claude/jobs/b94ca210/tmp/iris.sh job run --no-wait --target-cluster cw-us-east-08a --priority interactive \
  --cpu 1 --memory 3g --max-retries 1 -e WANDB_MODE disabled -e MARIN_PREFIX $ROOT/marin \
  --job-name "sftval119-mochi-$label${JOBSUFFIX:-}" -- python -m experiments.grug.moe_hero_ep.launch_hero_sft "${args[@]}" --run 2>&1 \
  | grep -E "Job submitted|rror" | tail -2
