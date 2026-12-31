#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Adapted from the #172 serve_transfer.sh recipe. No persistent weight mirror.
set -euo pipefail
unset HF_TOKEN WANDB_API_KEY
name=${1:?supply a unique run name}
case "${2:?snowball, qwen, contrast or direct}" in
    snowball|contrast|direct)
        model=open-athena/Marin-Snowball-67B-A2B-v0.25
        rev=e7237d90a6f4c572c3f7d2defaa618f1ff8e94f2
        served="$model@$rev"
        weights=(--vllm-arg="--revision=$rev")
        if [[ "$2" != snowball ]]; then
            weights=(--tokenizer "$served")
            model="s3://marin-us-east-02a/tmp/ttl=7d/ih233/checkpoints/ih233/events-$2/2026.12.30.1/hf/step-23"
            served="ih233-events-$2@2026.12.30.1-step-23"
        fi
        engine=(--tensor-parallel-size 1 --data-parallel-size 4 --vllm-source marin-fork
            --vllm-arg=--reasoning-parser=grug --vllm-arg=--enable-expert-parallel
            --vllm-arg=--load-format=runai_streamer --vllm-arg='--model-loader-extra-config={"distributed":true}')
        ;;
    qwen)
        model=Qwen/Qwen3.6-35B-A3B
        rev=995ad96eacd98c81ed38be0c5b274b04031597b0
        served="$model@$rev"
        weights=(--vllm-arg="--revision=$rev")
        engine=(--tensor-parallel-size 2 --data-parallel-size 1 --vllm-arg=--reasoning-parser=qwen3
            --vllm-arg='--limit-mm-per-prompt={"image":0,"video":0}')
        ;;
    *) exit 2 ;;
esac
gpu=H100x4
if [[ "$2" == qwen ]]; then gpu=H100x2; fi
shift 2
placement=(--target-cluster cw-us-west-01a --cpu 32 --memory 320g)
if [[ ${1:-} == --compact ]]; then
    placement=(--target-cluster cw-rno2a --cpu 8 --memory 256g)
    if [[ "$gpu" == H100x2 ]]; then placement=(--target-cluster cw-rno2a --cpu 4 --memory 128g); fi
    shift
fi
if [[ $# -gt 1 || ( $# == 1 && $1 != --dry-run ) ]]; then exit 2; fi
uv run --no-sync marin-serve iris "$model" --served-model-name "$served" \
    "${placement[@]}" --name "ih233-$name" --cluster marin --priority batch --gpu "$gpu" --disk 320g \
    "${engine[@]}" "${weights[@]}" --max-model-len 16384 --max-num-batched-tokens 7168 \
    --tracking-category inference --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/233 \
    --description 'Measure paired decisions and execution on multi-turn instructions' \
    --timeout-hours 1 --max-retries-preemption 16 --no-cache --no-wait "$@"
