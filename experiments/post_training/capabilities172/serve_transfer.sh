#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Serve a released base or a specific successful export on the same backend.
set -euo pipefail
# Full panels include two transfer passes and the controlled diagnostics.
timeout_hours=0.90
if [[ ${1:-} == --supplement ]]; then
    timeout_hours=0.20
    shift
elif [[ ${1:-} == --revision ]]; then
    timeout_hours=0.50
    shift
elif [[ ${1:-} == --state ]]; then
    timeout_hours=0.34
    shift
fi
if [[ $# -lt 2 || $# -gt 3 || ! "$1" =~ ^[a-z0-9-]+$ || ( $# == 3 && "$3" != --dry-run ) ]]; then
    echo 'Usage: serve_transfer.sh [--supplement|--state|--revision] RUN_TAG base|pretrained|TERMINAL_JSON [--dry-run]' >&2
    exit 2
fi
unset HF_TOKEN WANDB_API_KEY
base=open-athena/Marin-Snowball-67B-A2B-v0.1
revision=adc0078a19a4383bc998fcdb43867b3360baf5f3
target=cw-us-east-02a
if [[ "$2" == pretrained ]]; then
    target=cw-rno2a
    model=open-athena/snowball-67b-a2b-base-262k-qk175-skew8
    flags=(--vllm-arg=--revision=058ecaf27b9e4f37219df221a51e7d490d58ec3d)
elif [[ "$2" == base ]]; then
    model="$base"
    flags=(--vllm-arg="--revision=$revision")
else
    model="$(uv run --no-sync python - "$2" "$1" <<'PY'
import sys
from pathlib import Path
from experiments.post_training.capabilities172.transfer_eval import CARDS_EXPORTS, model

binding = model(Path(sys.argv[1]))
if binding.receipt_sha256 in CARDS_EXPORTS:
    if sys.argv[2] != CARDS_EXPORTS[binding.receipt_sha256] + "-span26":
        raise ValueError("Serving tag must match the verified cards arm")
elif not binding.api_model.startswith("s3://marin-us-east-02a/marin/checkpoints/ih172/"):
    raise ValueError("Expected a Snowball #172 policy export in the serving region")
print(binding.api_model)
PY
)"
    flags=(--tokenizer "$base@$revision")
fi
uv run --no-sync marin-serve iris "$model" --served-model-name "$model" \
    --name "ih172-$1" --cluster marin --target-cluster "$target" --priority batch \
    --gpu H100x4 --cpu 32 --memory 256g --disk 320g \
    --tensor-parallel-size 1 --data-parallel-size 4 --vllm-source marin-fork \
    --vllm-arg=--reasoning-parser=grug --vllm-arg=--enable-expert-parallel \
    --vllm-arg=--load-format=runai_streamer --vllm-arg='--model-loader-extra-config={"distributed":true}' \
    --max-model-len 8192 --max-num-batched-tokens 7168 \
    --tracking-category inference --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 \
    --description 'Check reasoning, instruction following and edit preservation on Snowball' \
    --timeout-hours "$timeout_hours" --max-retries-preemption 1 --no-cache --no-wait "${flags[@]}" "${@:3}"
