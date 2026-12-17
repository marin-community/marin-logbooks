#!/bin/bash
# Usage: mochiko_sft.sh <size> <jax port> [job-name suffix]
# Submit the Mochiko SFT-at-262K stage for one rung from the replay-sample checkout (bc2d5f6786); the context
# stages come from cache. W&B is disabled because no W&B secret is available to the job; metrics are in the
# run's tracker_metrics.jsonl.
SP=${SP:?set SP to a scratch directory}
W=$WORKTREES/mochiko-sft-replay-sample
export PATH=$HOME/.local/bin:$PATH USER=dml LOGNAME=dml
cd $W && flock -x $SP/iris.lock .venv/bin/iris --cluster=marin job run --no-wait --enable-extra-resources \
  --target-cluster cw-rno2a --priority production --cpu 2 --memory 8GB --disk 32GB \
  --secret-behavior isolate \
  --job-name "mochiko-sft-$1${3:-}" \
  -e MARIN_PREFIX s3://marin-us-east-02a/marin -e WANDB_MODE disabled -e IRIS_PORT_JAX "$2" \
  -- python -m experiments.grug.moe_hero_ep.mochiko --size "$1" --version 2026.12.16.1 --run
