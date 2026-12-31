#!/bin/bash
# Run from Marin b84100c4d5098b902de235dd213f27eaff0c25f8. Copy scratch_olymp/sample.py
# from marin-logbooks 010803c9238de1297f58fb5c369938ad116509a0 into that same path first.
set -euo pipefail
root=s3://marin-us-east-02a/marin
case "$1" in
  prepare)
    mkdir -p scratch_olymp/tokenizer
    cp "$(dirname "$0")/d2048.py" scratch_olymp/d2048.py
    for file in tokenizer.json tokenizer_config.json chat_template.jinja; do
      uv run --frozen fsutil cp "$root/exports/grug/mochiko/d1536-sft-step124326/hf-bf16/$file" "scratch_olymp/tokenizer/$file"
    done
    ;;
  score)
    shard=${2:?shard index from 0 through 3}
    pass=${3:?pass number}
    uv run --frozen iris --cluster=marin job run --no-wait --priority batch --tracking-category evaluation \
      --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/67 \
      --description "Score Mochiko d2048 SFT step 302416 on hinted OlympiadBench shard $shard of 0-3" \
      --gpu H100x1 --cpu 12 --memory 128GB --disk 150GB --enable-extra-resources --secret-behavior isolate \
      --job-name "mochiko67-d2048-s$shard-p$pass" -- python -m scratch_olymp.d2048 "$shard" "$pass" "${@:4}"
    ;;
  *) exit 2 ;;
esac
