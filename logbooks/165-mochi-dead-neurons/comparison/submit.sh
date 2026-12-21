#!/usr/bin/env bash
# Submit a batch-priority frozen prefix-loss evaluation job on cw-us-east-08a (in-region for s3://marin-us-east-02a).
# Dry-run by default: pass --submit as the last argument to actually submit.
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <job-name> <gb200-count:1|4> <target...> [--submit]" >&2
  exit 2
fi

job_name=$1
gpu_count=$2
shift 2

submit=0
targets=()
for arg in "$@"; do
  if [[ "$arg" == "--submit" ]]; then
    submit=1
  else
    targets+=("$arg")
  fi
done

case "$gpu_count" in
  1)
    gpu_flag=(--gpu GB200x1 --cpu 24 --memory 180GB --disk 180GB)
    ;;
  4)
    gpu_flag=(--gpu GB200x4 --cpu 96 --memory 640GB --disk 400GB)
    ;;
  *)
    echo "Unsupported gb200-count: $gpu_count (expected 1 or 4)" >&2
    exit 2
    ;;
esac

here=$(cd "$(dirname "$0")" && pwd)
cmd=(
  uv run --no-sync iris --cluster=marin job run
  --no-wait
  --job-name "$job_name"
  --priority batch
  --target-cluster cw-us-east-08a
  --region us-east-08a
  "${gpu_flag[@]}"
  --extra gpu
  --enable-extra-resources
  --timeout 2400
  --secret-behavior isolate
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/165
  --tracking-category evaluation
  -e JAX_PLATFORMS cuda
  -e JAX_ENABLE_PGLE false
  -e XLA_PYTHON_CLIENT_MEM_FRACTION 0.80
  -e WANDB_MODE disabled
  -e OPENBLAS_NUM_THREADS 1
  -e PALOMA_ROOT "${PALOMA_ROOT:-s3://marin-us-east-02a/marin/paloma}"
  --description "Frozen prefix routed-layer muting eval for ${targets[*]}"
  -- python -c "$(cat "$here/eval_prefix.py")" "${targets[@]}"
)

if [[ "$submit" -eq 0 ]]; then
  printf 'DRY RUN: '
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

"${cmd[@]}"
