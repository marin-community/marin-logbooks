#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
name=$1
probe=$2
shift 2
resources=(--target-cluster cw-us-east-02a --region us-east-02a --cpu 12 --memory 48GB)
case "$probe" in
  activity|ablate)
    resources=(--target-cluster cw-us-east-08a --gpu GB200x1 --extra gpu --cpu 24 --memory 160GB --disk 180GB
      -e JAX_PLATFORMS cuda -e JAX_ENABLE_PGLE false -e XLA_PYTHON_CLIENT_MEM_FRACTION 0.75 -e WANDB_MODE disabled
      -e PALOMA_ROOT "${PALOMA_ROOT:?Set the regional Paloma prefix}") ;;
  measure|dynamics|trajectory|counterfactual) ;;
  *) exit 2 ;;
esac
uv run --no-sync iris --cluster=marin job run --no-wait --job-name "$name" --priority batch \
  "${resources[@]}" --enable-extra-resources --timeout 1800 --secret-behavior isolate --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/165 --tracking-category evaluation \
  -e RUN_ROOT "${RUN_ROOT:?Set the root of the training run directories}" -e COHORT_STEP "${COHORT_STEP:-3072}" \
  -e PARAMS_KEY "${PARAMS_KEY:-master_params}" -e RATE "${RATE:-1}" -e OPENBLAS_NUM_THREADS 1 \
  --description "Measure $probe for early routed neurons on small Mochi checkpoints" \
  -- python -c "$(cat "$here/$probe.py")" "$@"
