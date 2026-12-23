#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Use the same pinned checkpoints and serving backends as the #158 Django pilot.
set -euo pipefail
case "$1" in
    snow)
        model=open-athena/Marin-Snowball-67B-A2B-v0.1
        flags=(--gpu H100x4 --cpu 32 --memory 256g --disk 320g
               --tensor-parallel-size 1 --data-parallel-size 4 --vllm-source marin-fork
               --vllm-arg=--revision=adc0078a19a4383bc998fcdb43867b3360baf5f3
               --vllm-arg=--reasoning-parser=grug --vllm-arg=--enable-expert-parallel
               --vllm-arg=--load-format=runai_streamer --vllm-arg='--model-loader-extra-config={"distributed":true}')
        ;;
    qwen)
        model=Qwen/Qwen3-32B
        flags=(--gpu H100x2 --cpu 16 --memory 144g --disk 200g --tensor-parallel-size 2
               --vllm-arg=--revision=9216db5781bf21249d130ec9da846c4624c16137
               --vllm-arg='--default-chat-template-kwargs={"enable_thinking":false}')
        ;;
    *) echo 'Usage: serve_edits.sh snow|qwen RUN_TAG [--dry-run]' >&2; exit 2 ;;
esac
[[ "$2" =~ ^[a-z0-9-]+$ ]]
env -u HF_TOKEN -u WANDB_API_KEY uv run --no-sync marin-serve iris "$model" \
    --name "ih163-edit-$1-$2" --cluster marin --target-cluster cw-us-west-01a --priority batch \
    --max-model-len 8192 --max-num-batched-tokens 7168 --vllm-version 0.34.0 \
    --tracking-category inference --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/163 \
    --description 'Evaluate precise edits, conflict resolution, and user feedback across matched scenarios' \
    --timeout-hours 1 --max-retries-preemption 0 --no-cache --no-wait "${flags[@]}" "${@:3}"
