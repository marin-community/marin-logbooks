#!/bin/bash
# Step 0M pass 1: Mochi 535B writes lessons on GB200. The CPU job starts the 4x4 GB200 server as its child.
set -eu
cd <workdir>/wt
exec timeout 110 .venv/bin/iris --cluster=marin job run --no-wait --target-cluster <gb200-cluster> \
  --job-name pedagogical-rl-step0m-mochi --priority interactive --enable-extra-resources \
  --cpu 4 --memory 32GB --disk 64GB --timeout 28800 --max-retries 0 \
  --sync-package marin-core --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13820 \
  --description "Step 0M of the Pedagogical RL trial: sample Mochi 535B lessons with and without the gold answer" \
  -- python -m experiments.post_training.pedagogical_rl.teacher --model mochi-sft-step400407 \
  --inputs experiments/post_training/pedagogical_rl/step0_inputs_mochi.json \
  --output s3://<bucket>/<user>/pedagogical-rl/step0m-mochi/2026.12.24
