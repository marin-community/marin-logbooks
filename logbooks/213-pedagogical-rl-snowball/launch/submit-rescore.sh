#!/bin/bash
# Channel test: re-score lessons as private thinking and as a visible answer.
set -eu
cd <workdir>/wt
exec timeout 110 .venv/bin/iris --cluster=marin job run --no-wait --target-cluster <h100-cluster> \
  --job-name pedagogical-rl-step0-rescore --priority interactive --enable-extra-resources \
  --gpu H100x8 --cpu 64 --memory 512GB --disk 256GB --timeout 28800 --max-retries 0 \
  --sync-package marin-core --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13820 \
  --description "Pedagogical RL trial: re-score stored lessons as private thinking and as a visible answer" \
  -- python -m experiments.post_training.pedagogical_rl.rescore \
  --items s3://<bucket>/<user>/pedagogical-rl/step0-rescore/2026.12.23/items.jsonl.gz --output s3://<bucket>/<user>/pedagogical-rl/step0-rescore/2026.12.23
