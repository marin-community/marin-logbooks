#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Adapted from the #172 serve_transfer.sh recipe. No persistent weight mirror.
set -euo pipefail
unset HF_TOKEN WANDB_API_KEY
name=${1:?supply a unique run name}
case "${2:?snowball or qwen}" in
    snowball)
        model=open-athena/Marin-Snowball-67B-A2B-v0.25
        rev=e7237d90a6f4c572c3f7d2defaa618f1ff8e94f2
        engine=(--tensor-parallel-size 1 --data-parallel-size 4 --vllm-source marin-fork
            --vllm-arg=--reasoning-parser=grug --vllm-arg=--enable-expert-parallel
            --vllm-arg=--load-format=runai_streamer --vllm-arg='--model-loader-extra-config={"distributed":true}')
        ;;
    qwen)
        model=Qwen/Qwen3.6-35B-A3B
        rev=995ad96eacd98c81ed38be0c5b274b04031597b0
        engine=(--tensor-parallel-size 2 --data-parallel-size 2 --vllm-arg=--reasoning-parser=qwen3
            --vllm-arg='--limit-mm-per-prompt={"image":0,"video":0}')
        ;;
    *) exit 2 ;;
esac
if [[ $# -gt 2 && ( $# != 3 || $3 != --dry-run ) ]]; then exit 2; fi
uv run --no-sync marin-serve iris "$model" --served-model-name "$model@$rev" \
    --name "ih233-$name" --cluster marin --priority batch --gpu H100x4 --cpu 32 --memory 320g --disk 320g \
    "${engine[@]}" --vllm-arg="--revision=$rev" --max-model-len 16384 --max-num-batched-tokens 7168 \
    --tracking-category inference --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/233 \
    --description 'Measure paired decisions and execution on multi-turn instructions' \
    --timeout-hours 1 --max-retries-preemption 1 --no-cache --no-wait "${@:3}"
