#!/bin/bash
# Stage 2 lessons: Mochi 535B on GB200, 16 GPUs as a child of this CPU job.
set -eu
cd <workdir>/wt
exec timeout 110 .venv/bin/iris --cluster=marin job run --no-wait --target-cluster <gb200-cluster> \
  --job-name pedagogical-rl-stage2-lessons --priority interactive --enable-extra-resources \
  --cpu 4 --memory 32GB --disk 64GB --timeout 28800 --max-retries 0 \
  --sync-package marin-core --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13820 \
  --description "Stage 2 of the Pedagogical RL trial: sample Mochi 535B lessons with and without the answer" \
  -- python -m experiments.post_training.pedagogical_rl.teacher --model mochi-sft-step400407 \
  --inputs experiments/post_training/pedagogical_rl/stage2_inputs.json.gz \
  --output s3://<bucket>/<user>/pedagogical-rl/stage2/lessons/2026.12.24
