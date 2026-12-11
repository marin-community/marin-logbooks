#!/bin/bash
# usage: serve.sh <job-name> <model location>
set -e
# Export CoreWeave S3 credentials first (uv run iris --cluster=marin auth cw-s3-creds).
# Run from a Marin checkout whose marin-serve stages object-store weights locally (see notebook).
# Exports without tokenizer files (s3 paths) borrow the SFT tokenizer; HF repos carry their own.
TOK=""; case "$2" in s3://*) TOK="--vllm-arg=--tokenizer --vllm-arg=open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21";; esac
exec env -u MARIN_PREFIX -u DAYTONA_API_KEY uv run marin-serve iris "$2" --name "$1" \
  --gpu H100x8 --target-cluster cw-us-east-02a --priority interactive \
  --vllm-source marin-fork --tensor-parallel-size 1 --data-parallel-size 8 \
  --vllm-arg=--enable-expert-parallel \
  $TOK \
  --vllm-arg=--no-enable-prefix-caching \
  --max-model-len 262144 --max-num-batched-tokens 16384 \
  --cpu 32 --memory 512g --disk 500g --timeout-hours 6 --proxy-timeout 1800 \
  --tracking-category evaluation --description "Held-out SFT loss scoring via vLLM prompt logprobs" \
  --no-wait
