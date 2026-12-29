#!/bin/bash
# Teacher in no-thinking mode and with an 8K forced stop.
set -eu
cd <workdir>/wt
exec timeout 110 .venv/bin/iris --cluster=marin job run --no-wait --target-cluster <h100-cluster> \
  --job-name pedagogical-rl-step0-nothink --priority interactive --enable-extra-resources \
  --gpu H100x8 --cpu 64 --memory 512GB --disk 256GB --timeout 28800 --max-retries 0 \
  --sync-package marin-core --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13820 \
  --description "Pedagogical RL trial: teacher in no-thinking mode and with thinking cut at 8K tokens" \
  -- python -m experiments.post_training.pedagogical_rl.step0 \
  --output s3://<bucket>/<user>/pedagogical-rl/step0-nothink/2026.12.23 --inputs s3://<bucket>/<user>/pedagogical-rl/step0-nothink/2026.12.23/inputs.json.gz
