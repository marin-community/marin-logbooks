#!/bin/bash
# Submit one Snowflake ladder SFT run for marin-logbooks#125.
# Usage: sf_run.sh <job name> <width> <steps> <seed> [snowflake_pivot flags...]
# Run from the research worktree root. Env: CLUSTER (default cw-us-east-02a), PRIORITY (default interactive),
# RETRIES (default 3), VERSION.
set -u
name=$1 w=$2 n=$3 s=$4; shift 4
cluster=${CLUSTER:-cw-us-east-02a}
# The job layer delivers storage credentials to the launcher and its training child as secret files.
unset IRIS_USER CW_KEY_ID CW_KEY_SECRET AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY MARIN_PREFIX
extra=()
[ "$cluster" != cw-us-east-02a ] && extra+=(-e MARIN_PREFIX s3://marin-us-east-02a/marin)
uv run iris --cluster=marin job run --no-wait --target-cluster "$cluster" --priority "${PRIORITY:-interactive}" \
  --cpu 1 --memory 3g --max-retries "${RETRIES:-3}" -e WANDB_MODE disabled ${extra[@]+"${extra[@]}"} \
  -e XLA_PYTHON_CLIENT_MEM_FRACTION 0.95 ${SF_EXTRA_ENV:-} -e XLA_FLAGS --xla_gpu_per_fusion_autotune_cache_dir=/cache/xla/local-autotune \
  --tracking-category sft --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/125 \
  --description "Snowflake ladder SFT for the ladder-forecast study: d$w, $n updates, seed $s, flags: $*" \
  --job-name "$name" -- python -m experiments.grug_sft.snowflake_pivot --arm control --width "$w" --steps "$n" --seed "$s" \
  --wandb-project ladder-forecast-125 --version "${VERSION:-2026.12.11.1}" "$@" --run 2>&1 \
  | grep -E "Job submitted|rror|submitted" | tail -3
