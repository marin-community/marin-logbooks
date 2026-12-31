#!/bin/bash
# Run from Marin b84100c4d5098b902de235dd213f27eaff0c25f8. Copy scratch_olymp/sample.py
# from marin-logbooks 010803c9238de1297f58fb5c369938ad116509a0 into that same path first.
set -euo pipefail
root=s3://marin-us-east-02a/marin
matrix=$root/experiments/hinted-scaling-laws/olympiadbench-v2
model=$root/exports/grug/mochiko/d2048-sft-step302416/hf-bf16/
flags=(--target-cluster cw-us-east-02a --priority batch --tracking-category evaluation
       --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/67)
comp='{"cudagraph_mode":"PIECEWISE","splitting_ops":["vllm::unified_attention_with_output","vllm::unified_kv_cache_update","vllm::grug_moe_short_conv"]}'
# The d2048 export contains weights only. Use the same tokenizer as the d1536 evaluation.
unset HF_TOKEN WANDB_API_KEY RIGGING_SECRETS_DIR
case "$1" in
  tokenizer)
    mkdir -p scratch_olymp/tokenizer
    for file in tokenizer.json tokenizer_config.json chat_template.jinja; do
      uv run --frozen fsutil cp "$root/exports/grug/mochiko/d1536-sft-step124326/hf-bf16/$file" "scratch_olymp/tokenizer/$file"
    done
    ;;
  serve)
    name=mochiko67-d2048b-r${2:?replica number}
    uv run --frozen marin-serve iris "$model" --cluster marin "${flags[@]}" \
      --description "Serve Mochiko d2048 SFT step 302416 for hinted OlympiadBench" \
      --tokenizer scratch_olymp/tokenizer --gpu H100x1 --memory 128GB --disk 150GB --name "$name" --endpoint-name "/serve/$name" \
      --max-model-len 8192 --dtype bfloat16 --max-num-batched-tokens 16384 \
      --vllm-source marin-fork --vllm-arg=--max-num-seqs=1024 "--vllm-arg=--compilation-config=$comp" \
      --timeout-hours 8 --no-wait "${@:3}"
    ;;
  sample)
    pass=${2:?pass number}
    urls=${3:?comma-separated internal replica URLs}
    uv run --frozen iris --cluster=marin job run "${flags[@]}" --no-wait \
      --description "Score Mochiko d2048 SFT on the #67 completion-format hint matrix" \
      --cpu 8 --memory 64GB --enable-extra-resources --secret-behavior isolate \
      --job-name "mochiko67-d2048-p$pass" -- python -m scratch_olymp.sample \
      --label mochiko_sft_d2048 --urls "$urls" --requests "$matrix/inputs/requests_paper_protocol.json.gz" \
      --out "$matrix/mochiko-sft" --tag ".p$pass" --concurrency 64 "${@:4}"
    ;;
  *) exit 2 ;;
esac
