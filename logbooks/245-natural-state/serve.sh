#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# Follow the public #233 serving recipe. Self-expire both jobs.
set -euo pipefail
unset HF_TOKEN WANDB_API_KEY
name="$1"
case "$name" in
snow)
    model=open-athena/Marin-Snowball-67B-A2B-v0.25
    revision=e7237d90a6f4c572c3f7d2defaa618f1ff8e94f2
    set -- --gpu H100x2 --cpu 12 --memory 192g --disk 320g --data-parallel-size 2 \
      --vllm-arg=--gpu-memory-utilization=0.93 --vllm-arg=--max-num-seqs=32 \
      --vllm-arg=--reasoning-parser=grug --vllm-arg=--enable-expert-parallel \
      --vllm-arg=--load-format=runai_streamer --vllm-arg='--model-loader-extra-config={"distributed":true}'
    ;;
qwen)
    model=Qwen/Qwen3.5-2B
    revision=15852e8c16360a2fea060d615a32b45270f8a8fc
    set -- --gpu H100x1 --cpu 8 --memory 64g --disk 64g \
      --vllm-arg='--limit-mm-per-prompt={"image":0,"video":0}'
    ;;
*) exit 2 ;;
esac
uv run --no-sync marin-serve iris "$model" --served-model-name "$model@$revision" \
    --vllm-arg="--revision=$revision" --vllm-source marin-fork --tensor-parallel-size 1 \
    --target-cluster cw-us-west-01a --cluster marin --priority interactive --name "state245-$name" \
    "$@" --max-model-len 8192 --max-num-batched-tokens 2048 \
    --tracking-category evaluation --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/245 \
    --description "Measure held-out artifact loss and paired state tracking on public sources" \
    --timeout-hours 0.5 --max-retries-preemption 2 --no-cache --no-wait

