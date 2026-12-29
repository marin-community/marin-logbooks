#!/bin/bash
# Test one Snowball checkpoint: submit-eval.sh NAME WEIGHTS.
set -eu
cd <workdir>/wt
NAME=$1; WEIGHTS=$2
exec timeout 110 .venv/bin/iris --cluster=marin job run --no-wait --target-cluster <h100-cluster> \
  --job-name pedagogical-rl-stage2-eval-$NAME --priority interactive --enable-extra-resources \
  --gpu H100x8 --cpu 64 --memory 512GB --disk 256GB --timeout 14400 --max-retries 0 \
  --sync-package marin-core --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13820 \
  --description "Pedagogical RL Stage 2: test checkpoint $NAME on 127 held-out tasks" \
  -- python -m experiments.post_training.pedagogical_rl.evaluate --weights "$WEIGHTS" \
  --output s3://<bucket>/<user>/pedagogical-rl/stage2/eval/$NAME --inputs experiments/post_training/pedagogical_rl/stage2_eval_inputs.json.gz
