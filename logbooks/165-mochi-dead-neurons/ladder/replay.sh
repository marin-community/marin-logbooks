#!/usr/bin/env bash
# Run from a clean archive of Marin 6a904a52e706a0474157964ba51f1ce80b2bbc64 with replay.patch applied.
set -euo pipefail
: "${IRIS_USER:?Set your Iris user}"
name=${1:?Choose a unique md-replay32-* run name}
[[ "$name" =~ ^md-replay32-[a-z0-9-]+$ ]]
root="s3://marin-us-east-02a/marin/users/$IRIS_USER/grug/$name"
args=(--run-id "$name" --size d2048 --num-layers 32 --num-experts 512 --racks 1 --batch-size 4096
      --max-grad-norm 1.0 --num-steps 80680 --checkpoint-every 16136 --output-path "$root"
      --version 2026.12.23 --data-store 2026.08.16-us-east-06a)
if [[ "${2:-}" != --submit ]]; then
    PYTHONPATH="$PWD:$(printf '%s:' "$PWD"/lib/*/src)" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 \
      XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run --no-sync python "$(dirname "$0")/replay_test.py"
    printf '%q ' "${args[@]}"
    printf '\n'
    exit
fi
uv run --no-sync iris --cluster=marin job run --no-wait --enable-extra-resources \
  --target-cluster cw-us-east-08a --region us-east-08a --priority batch --cpu 2 --memory 8GB --disk 32GB \
  --max-retries 0 --secret-behavior isolate --job-name "$name-coord" --tracking-category pre-training \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/165 \
  --description "Measure early expert neuron norms and gradient decline in the first 1200 updates of the Mochi d2048 32-layer run" \
  -e WANDB_MODE disabled -e IRIS_PORT_JAX 32631 \
  -- python -m experiments.grug.moe_hero_ep.launch_scaling_ladder "${args[@]}" --run
