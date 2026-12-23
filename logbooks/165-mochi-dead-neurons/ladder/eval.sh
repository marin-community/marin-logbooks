#!/usr/bin/env bash
set -euo pipefail
: "${IRIS_USER:?Set your Iris user}"
DN=$(cd "$(dirname "$0")" && pwd)
region=$1
name=$2
count=$3
shift 3
case $region in
 us-east-02a) gpu=H100 ;;
 us-east-08a) gpu=GB200 ;;
 *) exit 1 ;;
esac
uv run --no-sync iris --cluster=marin job run --no-wait --job-name "$name" --priority batch --exclude '^logbooks/.*[.]html$' \
  --target-cluster "cw-$region" --region "$region" --gpu "${gpu}x$count" --cpu "$((count*18))" --memory "$((count*88))GB" --disk 120GB \
  --extra gpu --enable-extra-resources --timeout 5400 --secret-behavior isolate \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/165 --tracking-category evaluation \
  -e JAX_PLATFORMS cuda -e JAX_ENABLE_PGLE false -e XLA_PYTHON_CLIENT_MEM_FRACTION 0.86 \
  -e WANDB_MODE disabled -e OPENBLAS_NUM_THREADS 1 \
  --description "Frozen Mochi checkpoint comparisons on 64 Paloma excerpts, routed/shared/joint prefix and isolated ablations" \
  -- python -c "$(cat "$DN/eval_ladder.py")" "$@"
