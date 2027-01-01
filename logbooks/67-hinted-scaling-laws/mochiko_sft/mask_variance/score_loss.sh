#!/bin/bash
set -euo pipefail
width=$1
mode=$2
uv run --frozen iris --cluster=marin job run --no-wait --priority batch --tracking-category evaluation \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/67 \
  --description "#67 teacher force visible words d$width" --timeout 7200 \
  --gpu H100x1 --cpu 12 --memory 128GB --disk 150GB --enable-extra-resources --secret-behavior isolate \
  --job-name "nll67-d$width-$mode" -- python -m scratch_olymp.surprisal "$width" "$mode"
