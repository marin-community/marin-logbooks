#!/bin/bash
# Step 0M pass 2: score Mochi lessons under frozen Snowball.
set -eu
cd <workdir>/wt
exec timeout 110 .venv/bin/iris --cluster=marin job run --no-wait --target-cluster <h100-cluster> \
  --job-name pedagogical-rl-step0m-score --priority interactive --enable-extra-resources \
  --gpu H100x8 --cpu 64 --memory 512GB --disk 256GB --timeout 28800 --max-retries 0 \
  --sync-package marin-core --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13820 \
  --description "Pedagogical RL trial: Step 0M, score Mochi lessons under frozen Snowball as private thinking and as a visible answer" \
  -- python -m experiments.post_training.pedagogical_rl.rescore \
  --items s3://<bucket>/<user>/pedagogical-rl/step0m-mochi-score/2026.12.24/items.jsonl.gz --output s3://<bucket>/<user>/pedagogical-rl/step0m-mochi-score/2026.12.24
