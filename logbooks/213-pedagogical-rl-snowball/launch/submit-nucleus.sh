#!/bin/bash
# Teacher rerun at temperature 0.9, top-p 0.95. Submit only if the fallback slice passes the copying gate.
set -eu
cd <workdir>/wt
exec timeout 110 .venv/bin/iris --cluster=marin job run --no-wait --target-cluster <h100-cluster> \
  --job-name pedagogical-rl-step0-fallback-nucleus --priority interactive --enable-extra-resources \
  --gpu H100x8 --cpu 64 --memory 512GB --disk 256GB --timeout 28800 --max-retries 0 \
  --sync-package marin-core --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13820 \
  --description "Step 0 of the Pedagogical RL trial: sample Snowball SFT with and without the gold answer, then score the lessons as student text" \
  -- python -m experiments.post_training.pedagogical_rl.step0 \
  --output s3://<bucket>/<user>/pedagogical-rl/step0-fallback-nucleus/2026.12.23 --inputs experiments/post_training/pedagogical_rl/step0_inputs_fallback_nucleus.json
