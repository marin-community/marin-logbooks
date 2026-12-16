#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
#
# Reproducible Iris submission commands for Packed Snowball (#134 capstone)
# and the Phase 1 n10000 main-entrypoint reproduction ablation.
# Always submit from a clean, committed, pushed checkout of benfeuer/packed-snowball.

set -euo pipefail

stage="${1:?usage: packed_snowball_launch.sh <stage>}"

case "$stage" in
  decontam-and-manifest-v2)
    uv run --no-project iris --cluster=marin job run \
      --job-name sftscale134-packed-decontam-and-manifest-v2 \
      --target-cluster cw-rno2a \
      --priority batch \
      --timeout 0 \
      --secret-behavior isolate \
      --enable-extra-resources \
      --cpu 4 --memory 32GB \
      --no-wait \
      -- bash -lc "set -euo pipefail
uv run python -m experiments.sft_new_mix.decontaminate_phase3_chat
uv run python -m experiments.sft_new_mix.build_packed_snowball_manifest
"
    ;;
  phase1-n10000-repro-manifest)
    uv run --no-project iris --cluster=marin job run \
      --job-name sftscale134-phase1-n10000-repro-manifest-v1 \
      --target-cluster cw-rno2a \
      --priority batch \
      --timeout 0 \
      --secret-behavior isolate \
      --enable-extra-resources \
      --cpu 4 --memory 32GB \
      --no-wait \
      -- uv run python -m experiments.sft_new_mix.build_phase1_n10000_repro_manifest
    ;;
  prepare-base)
    uv run --no-project iris --cluster=marin job run \
      --job-name sftscale134-packed-prepare-base-v1 \
      --target-cluster cw-rno2a \
      --priority batch \
      --timeout 0 \
      --secret-behavior isolate \
      --enable-extra-resources \
      --cpu 4 --memory 32GB --disk 32GB \
      --no-wait \
      -- env MARIN_PREFIX=s3://marin-rno2a/marin \
         uv run python -m experiments.sft_new_mix.prepare_packed_snowball_base
    ;;
  phase1-n10000-repro)
    uv run --no-project iris --cluster=marin job run \
      --job-name sftscale134-phase1-n10000-repro-v5 \
      --target-cluster cw-rno2a \
      --priority interactive \
      --timeout 0 \
      --secret-behavior isolate \
      --secret-ref secret/tasks/users/me/wandb \
      --enable-extra-resources \
      --cpu 4 --memory 16GB \
      --no-wait \
      -- env MARIN_PREFIX=s3://marin-rno2a/marin \
         uv run python -m experiments.post_training.snowball_sft \
         --preset phase1-n10000-repro --run
    ;;
  smoke-v2)
    uv run --no-project iris --cluster=marin job run \
      --job-name sftscale134-packed-smoke-v2 \
      --target-cluster cw-rno2a \
      --priority interactive \
      --timeout 0 \
      --secret-behavior isolate \
      --secret-ref secret/tasks/users/me/wandb \
      --enable-extra-resources \
      --cpu 4 --memory 16GB \
      --no-wait \
      -- env MARIN_PREFIX=s3://marin-rno2a/marin \
         uv run python -m experiments.post_training.snowball_sft \
         --preset packed-snowball-262k-16node-smoke --run
    ;;
  packed-snowball)
    uv run --no-project iris --cluster=marin job run \
      --job-name sftscale134-packed-train-v1 \
      --target-cluster cw-rno2a \
      --priority interactive \
      --timeout 0 \
      --secret-behavior isolate \
      --secret-ref secret/tasks/users/me/wandb \
      --enable-extra-resources \
      --cpu 4 --memory 16GB \
      --no-wait \
      -- env MARIN_PREFIX=s3://marin-rno2a/marin \
         uv run python -m experiments.post_training.snowball_sft \
         --preset packed-snowball-262k-16node --run
    ;;
  *)
    echo "Unknown stage: $stage" >&2
    exit 2
    ;;
esac
