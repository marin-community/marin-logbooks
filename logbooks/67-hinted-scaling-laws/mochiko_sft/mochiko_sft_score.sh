#!/bin/bash
# Usage: mochiko_sft_score.sh <size> <sft run dir (s3, holds checkpoints/)> <training job to wait for, or -> <serve memory>
# Export a Mochiko SFT checkpoint, then score it on hinted OlympiadBench (paper protocol, 13,818 prompts).
set -u
SP=${SP:?set SP to a scratch directory}
R=$WORKTREES/hinted-olymp-rerun
size=$1 run=$2 train=$3 mem=$4
export PATH=$HOME/.local/bin:$PATH USER=dml LOGNAME=dml
source $SP/cwcreds.sh
IRIS="flock -x $SP/iris.lock $R/.venv/bin/iris"
state() { timeout 100 $IRIS --cluster=marin job list --prefix "$1" --limit 30 2>/dev/null | awk -v j="$1" '$1==j {print $2}' | head -1; }
wait_job() { while true; do s=$(state "$1"); case "$s" in succeeded|failed|killed|worker_failed) echo "$s"; return;; esac; sleep 120; done; }
log() { echo "$(date -u +%T) mochiko_sft_$size: $*"; }
cd $R
if [ "$train" != "-" ]; then s=$(wait_job "$train"); log "training $train $s"; [ "$s" = succeeded ] || exit 1; fi
step=$(flock -x $SP/iris.lock $R/.venv/bin/fsutil ls "$run/checkpoints/" 2>/dev/null | grep -o "step-[0-9]*" | sed 's/step-//' | sort -n | tail -1)
[ -n "$step" ] || { log "no checkpoint under $run"; exit 1; }
dest=s3://marin-us-east-02a/marin/exports/grug/mochiko/$size-sft-step$step/hf-bf16
log "checkpoint step $step -> $dest"
if ! flock -x $SP/iris.lock $R/.venv/bin/fsutil ls "$dest/" 2>/dev/null | grep -q "export-manifest.json"; then
  for a in 1 2 3; do
    name=mochiko-sftexp-$size-a$a
    s=$(state /dml/$name)
    [ -z "$s" ] && $IRIS --cluster=marin job run --no-wait --target-cluster cw-rno2a --priority production --cpu 32 --memory 256GB --disk 300GB \
      --extra cpu --enable-extra-resources --secret-behavior isolate --job-name "$name" -e MARIN_PREFIX s3://marin-us-east-02a/marin -- \
      python -m scratch_olymp.export_sft "$size" "$run/checkpoints/step-$step" "$dest" "$(git -C $R rev-parse HEAD)" > $SP/v2/logs/job-$name.log 2>&1
    s=$(wait_job /dml/$name); log "export attempt $a $s"; [ "$s" = succeeded ] && break
  done
  [ "$s" = succeeded ] || { log "export gave up"; exit 1; }
fi
COMP='{"cudagraph_mode":"PIECEWISE","splitting_ops":["vllm::unified_attention_with_output","vllm::unified_kv_cache_update","vllm::grug_moe_short_conv"]}'
V=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2
REQ=$V/inputs/requests_paper_protocol.json.gz NEED=13818 bash $SP/v2/rung_full.sh mochiko-sft mochiko_sft_$size "$dest/" 1 4 "$mem" \
  --max-model-len 8192 --vllm-source marin-fork "--vllm-arg=--compilation-config=$COMP"
