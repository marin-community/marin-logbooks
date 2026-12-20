#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Run from the repository root. Launch each model separately so a partial submission is resumable.
set -euo pipefail

common=(
    --cluster marin --target-cluster cw-rno2a --no-cache
    --max-model-len 8192 --max-num-batched-tokens 4096
    --vllm-version 0.34.0 --timeout-hours 1 --max-retries-preemption 0 --no-wait
    --tracking-category inference --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/158
)

case "$1" in
    snowball)
        uv run marin-serve iris open-athena/Marin-Snowball-67B-A2B-v0.1 "${common[@]}" \
            --name user158-snow-da023e --gpu H100x4 --cpu 32 --memory 256g --disk 320g \
            --tensor-parallel-size 1 --data-parallel-size 4 --vllm-source marin-fork \
            --max-model-len 32768 --max-num-batched-tokens 7168 \
            --vllm-arg=--revision=adc0078a19a4383bc998fcdb43867b3360baf5f3 \
            --vllm-arg=--enable-auto-tool-choice --vllm-arg=--tool-call-parser=hermes \
            --vllm-arg=--reasoning-parser=grug --vllm-arg=--enable-expert-parallel \
            --vllm-arg=--load-format=runai_streamer --vllm-arg='--model-loader-extra-config={"distributed":true}' \
            --description 'Evaluate Snowball on full and conversational Django issues with repository tools' "${@:2}"
        ;;
    qwen|warm)
        if [[ "$1" == qwen ]]; then
            model=Qwen/Qwen3-32B
            agent=(--name user158-qwen-4ce8ed --vllm-arg=--revision=9216db5781bf21249d130ec9da846c4624c16137)
        else
            model=s3://marin-us-east-08a/marin/models/user-model-158/user158-warm-7b0392/merged
            agent=(--name user158-agent-6e244f --served-model-name user158-warm
                   --tokenizer Qwen/Qwen3-32B@9216db5781bf21249d130ec9da846c4624c16137)
        fi
        uv run marin-serve iris "$model" "${common[@]}" "${agent[@]}" \
            --gpu H100x2 --tensor-parallel-size 2 --cpu 16 --memory 144g --disk 200g \
            --vllm-arg=--enable-auto-tool-choice --vllm-arg=--tool-call-parser=hermes \
            --vllm-arg='--default-chat-template-kwargs={"enable_thinking":false}' \
            --description 'Measure prompted user fidelity and run the same agent on matched clarification tasks' "${@:2}"
        ;;
    flipped)
        uv run marin-serve iris microsoft/UserLM-8b "${common[@]}" \
            --name user158-flipped-4ce8ed --gpu H100x1 --tensor-parallel-size 1 --cpu 8 --memory 64g --disk 100g \
            --vllm-arg=--revision=ce576a239996496f13d100df0d987ae6a30f5629 \
            --description 'Measure flipped UserLM fidelity on held-out clarification tasks' "${@:2}"
        ;;
    adapted)
        uv run marin-serve iris s3://marin-us-east-08a/marin/models/user-model-158/user158-adapt-cb8b57/merged \
            "${common[@]}" --name user158-flipped-cb8b57 --gpu H100x1 --tensor-parallel-size 1 \
            --cpu 8 --memory 64g --disk 100g --served-model-name user158-adapted \
            --tokenizer microsoft/UserLM-8b@ce576a239996496f13d100df0d987ae6a30f5629 \
            --description 'Measure user-only SFT and DPO on matched clarification tasks' "${@:2}"
        ;;
    *) echo "Usage: $0 {snowball|qwen|warm|flipped|adapted} [--dry-run]" >&2; exit 2 ;;
esac
