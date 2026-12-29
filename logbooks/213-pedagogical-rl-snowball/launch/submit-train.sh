#!/bin/bash
# Train one arm: submit-train.sh ARM LR STEPS VERSION. 32 H100 as a child of this CPU job.
# Everything the run writes goes under a 14-day expiring prefix.
set -eu
ARM=$1; LR=$2; STEPS=$3; VERSION=$4; ROOT=s3://<bucket>/<run-root>
cd <workdir>/wt
exec timeout 110 .venv/bin/iris --cluster=marin job run --no-wait --target-cluster <h100-cluster> \
  --job-name pedagogical-rl-stage2-train-$ARM-lr$LR-$VERSION --priority interactive --enable-extra-resources \
  --cpu 2 --memory 8GB --disk 32GB --timeout 14400 --max-retries 0 --extra cpu --extra dedup \
  --sync-package marin-core --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13820 \
  --description "Pedagogical RL Stage 2: SFT of Snowball on Mochi lessons, arm $ARM, learning rate $LR" \
  -e MARIN_PREFIX $ROOT \
  -- python -m experiments.post_training.pedagogical_rl.stage2 --arm $ARM --lessons-root $ROOT/lessons/2026.12.24 \
  --learning-rate $LR --steps $STEPS --version $VERSION --run
