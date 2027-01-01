#!/bin/bash
# Run in the prepared b84100c4d5 checkout with d2048.sh's tokenizer and sample.py.
set -euo pipefail
case "$1" in
  prepare)
    test "$(git rev-parse HEAD)" = b84100c4d5098b902de235dd213f27eaff0c25f8
    test "$(git hash-object scratch_olymp/sample.py)" = a8e4ef4c4f29fbf2d138d5dba216e27764b52460
    test -s scratch_olymp/tokenizer/tokenizer.json
    cp "$(dirname "$0")"/{driver,masks}.py "$(dirname "$0")/../d2048.py" scratch_olymp/
    ;;
  main|redact)
    arm=$1 width=$2 shard=$3 tag=$4
    timeout=$((1798833840-$(date +%s)))
    test "$timeout" -gt 600
    uv run --frozen iris --cluster=marin job run --no-wait --priority batch --tracking-category evaluation \
      --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/67 \
      --description "#67 independent masks $arm d$width shard $shard" --timeout "$timeout" \
      --gpu H100x1 --cpu 12 --memory 128GB --disk 150GB --enable-extra-resources --secret-behavior isolate \
      --job-name "mask67-$arm-d$width-s$shard-$tag" -- python -m scratch_olymp.driver "$width" "$arm" "$shard" "$tag" "${@:5}"
    ;;
  *) exit 2 ;;
esac
