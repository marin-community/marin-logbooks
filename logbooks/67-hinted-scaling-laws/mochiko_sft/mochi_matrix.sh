#!/bin/bash
# Use the same Marin checkout, sample.py and tokenizer as d2048.sh prepare.
set -euo pipefail
tag=${1:?unique pass tag}
cp "$(dirname "$0")/mochi_matrix.py" scratch_olymp/mochi_matrix.py
uv run --frozen iris --cluster=marin job run --no-wait --priority batch --tracking-category evaluation \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/67 \
  --description "Score Mochi-SFT step 400407 on the full OlympiadBench hint matrix" \
  --reserve GB200x4 --cpu 16 --memory 80GB --disk 70GB --enable-extra-resources --secret-behavior isolate \
  --job-name "mochi67-matrix-$tag" -- python -m scratch_olymp.mochi_matrix "$@"
