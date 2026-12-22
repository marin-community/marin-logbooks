#!/usr/bin/env bash
# Evaluate only the 393491 BF16 export. Check current allocations before submission.
set -euo pipefail
: "${IRIS_USER:?Set your Iris user}"
here=$(cd "$(dirname "$0")" && pwd)
uv run --no-sync iris --cluster=marin job run --no-wait --job-name "$1" --priority batch \
  --target-cluster cw-us-east-08a --region us-east-08a --gpu GB200x4 --cpu 96 --memory 640GB --disk 120GB \
  --extra gpu --enable-extra-resources --timeout 5400 --secret-behavior isolate \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/165 --tracking-category evaluation \
  -e JAX_PLATFORMS cuda -e JAX_ENABLE_PGLE false -e XLA_PYTHON_CLIENT_MEM_FRACTION 0.80 \
  -e WANDB_MODE disabled -e OPENBLAS_NUM_THREADS 1 \
  --description "Score 280 routed, shared and joint masks on 64 Paloma excerpts with one streamed BF16 Mochi 535B base checkpoint" \
  -- python -c "$(cat "$here/full_prefix.py")"
