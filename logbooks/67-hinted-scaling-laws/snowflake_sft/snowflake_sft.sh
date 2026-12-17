#!/bin/bash
# Usage: snowflake_sft.sh <size> <model: HF repo, or "export">
# Score an SFT'd Snowflake rung on hinted OlympiadBench (paper protocol, 13,818 prompts). With "export", first
# export the full-budget d1024 SFT checkpoint (users/dml/snowflake-contam/d1024/sft-clean/2026.12.03.1) to HF format.
set -u
SP=${SP:?set SP to a scratch directory}
R=$WORKTREES/hinted-olymp-rerun
W=$WORKTREES/pivot-ablation-12857
size=$1 model=$2
export PATH=$HOME/.local/bin:$PATH USER=dml LOGNAME=dml
source $SP/cwcreds.sh
IRIS="flock -x $SP/iris.lock $R/.venv/bin/iris"
state() { timeout 100 $IRIS --cluster=marin job list --prefix "$1" --limit 30 2>/dev/null | awk -v j="$1" '$1==j {print $2}' | head -1; }
wait_job() { while true; do s=$(state "$1"); case "$s" in succeeded|failed|killed|worker_failed) echo "$s"; return;; esac; sleep 60; done; }
log() { echo "$(date -u +%T) snowflake_sft_$size: $*"; }
if [ "$model" = export ]; then
  ckpt=s3://marin-us-east-08a/marin/users/dml/snowflake-contam/d1024/sft-clean/2026.12.03.1/checkpoints/step-262148
  model=s3://marin-us-east-02a/marin/exports/grug/snowflake/d1024-sft-step262148/hf-bf16
  if ! (cd $R && flock -x $SP/iris.lock .venv/bin/fsutil ls "$model/" 2>/dev/null | grep -q "config.json"); then
    for a in 1 2; do
      name=snowflake-sftexp-d1024-a$a
      s=$(state /dml/$name)
      [ -z "$s" ] && (cd $W && $IRIS --config $R/lib/iris/config/marin.yaml job run --no-wait --target-cluster cw-rno2a --priority production --cpu 8 --memory 64GB \
        --enable-extra-resources --secret-behavior isolate --job-name "$name" -- \
        python -m scratch_sfc.export_hf 1024 "$ckpt" "$model" --tokenizer s3://marin-us-east-02a/marin/grug_sft/tokenizer/2026.09.18 > $SP/v2/logs/job-$name.log 2>&1)
      s=$(wait_job /dml/$name); log "export attempt $a $s"; [ "$s" = succeeded ] && break
    done
    [ "$s" = succeeded ] || { log "export gave up"; exit 1; }
  fi
  model=$model/
fi
COMP='{"cudagraph_mode":"PIECEWISE","splitting_ops":["vllm::unified_attention_with_output","vllm::unified_kv_cache_update","vllm::grug_moe_short_conv"]}'
V=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2
cd $R
REQ=$V/inputs/requests_paper_protocol.json.gz NEED=13818 bash $SP/v2/rung_full.sh snowflake-sft snowflake_sft_$size "$model" 1 4 64g \
  --max-model-len 8192 --vllm-source marin-fork "--vllm-arg=--compilation-config=$COMP"
