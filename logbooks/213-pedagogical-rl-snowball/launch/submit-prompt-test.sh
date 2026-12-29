#!/bin/bash
# Teacher prompt test A (short) vs B (notes).
set -eu
cd <workdir>/wt
exec timeout 110 .venv/bin/iris --cluster=marin job run --no-wait --target-cluster <h100-cluster> \
  --job-name pedagogical-rl-step0-prompt-test --priority interactive --enable-extra-resources \
  --gpu H100x8 --cpu 64 --memory 512GB --disk 256GB --timeout 28800 --max-retries 0 \
  --sync-package marin-core --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13820 \
  --description "Pedagogical RL trial: compare two teacher prompts on cap rate, pass rate and student surprise" \
  -- python -m experiments.post_training.pedagogical_rl.step0 \
  --output s3://<bucket>/<user>/pedagogical-rl/step0-prompt-test/2026.12.23 --inputs experiments/post_training/pedagogical_rl/step0_inputs_prompt_test.json
