#!/bin/bash
# Score one Mix25 ladder checkpoint on the hero's held-out set (the 11 SFT and 4 replay sets of #121, as 65,536-token
# documents). Usage: m25_score.sh <width> <checkpoint step dir> <label>
# Run from the research worktree root. Env: CLUSTER (default cw-us-east-02a), PRIORITY (default interactive).
set -u
w=$1 ckpt=$2 label=$3
DOCS=s3://marin-us-east-02a/marin/experiments/mix25-lr-sweep/loss-eval/docs_hero_heldout.jsonl
OUT=s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/loss-eval
cluster=${CLUSTER:-cw-us-east-02a}
unset IRIS_USER CW_KEY_ID CW_KEY_SECRET AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY MARIN_PREFIX
extra=()
[ "$cluster" != cw-us-east-02a ] && extra+=(-e MARIN_PREFIX s3://marin-us-east-02a/marin)
uv run iris --cluster=marin job run --no-wait --target-cluster "$cluster" --priority "${PRIORITY:-interactive}" \
  --gpu H100x8 --cpu 32 --memory 400g --disk 200g --enable-extra-resources --extra gpu --max-retries 2 \
  ${extra[@]+"${extra[@]}"} \
  --tracking-category evaluation --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/125 \
  --description "Held-out loss of a Mix25 ladder SFT checkpoint for the ladder-forecast study: $label" \
  --job-name "lf125-score-$label" -- python scratch_mix25_lrsweep/score_levanter.py --size "d$w" --checkpoint "$ckpt" \
  --docs "$DOCS" --label "$label" --out "$OUT" 2>&1 | grep -E "Job submitted|rror" | tail -2
