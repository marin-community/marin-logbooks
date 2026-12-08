#!/bin/bash
# Usage: pipeline.sh <width> <arm dir> <version> <final step> <training job or -> <label>
# A "-" training job skips the wait; CKPT overrides the checkpoint path (used to score the untuned base).
# Waits for one Snowflake SFT run, exports its final checkpoint to HF, serves it on two H100x1 vLLM replicas,
# scores the held-out 10.05 documents (pivot-ablation docs_v2.jsonl), and stops the servers.
# Every Iris call holds one lock so parallel drivers do not exhaust local memory.
set -u
w=$1 arm=$2 version=$3 step=$4 train_job=$5 label=$6
WT=/home/exedev/src/marin/marin/.claude/worktrees/snowflake-lr-sweep
MAIN=/home/exedev/src/marin/marin
TMP=${LRSWEEP_TMP:?set LRSWEEP_TMP to the driver scratch directory}
IRIS=$TMP/iris.sh
LOCK=$TMP/iris.lock
OWNER=/david.lundgren@openathena.ai
CL=cw-us-east-02a
OUT=s3://marin-us-east-02a/marin/experiments/snowflake-lr-sweep
ckpt=${CKPT:-s3://marin-us-east-02a/marin/users/dml/pivot-ablation/d$w/$arm/$version/checkpoints/step-$step}
id=d$w-${arm#sft-}-$version
id=${id//./-}
hf=$OUT/hf/$id
export USER=dml LOGNAME=dml
unset IRIS_USER CW_KEY_ID CW_KEY_SECRET AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY MARIN_PREFIX
case $w in 512) mem=16g;; 768) mem=32g;; *) mem=64g;; esac
COMP='{"cudagraph_mode":"PIECEWISE","splitting_ops":["vllm::unified_attention_with_output","vllm::unified_kv_cache_update","vllm::grug_moe_short_conv"]}'

iris() { flock -x "$LOCK" timeout 300 "$IRIS" "$@"; }
log() { echo "$(date -u +%T) $label: $*"; }
state() { iris job list --prefix "$1" --limit 50 2>/dev/null | awk -v j="$1" '$1==j {print $2}' | head -1; }
wait_job() {
  missing=0
  while true; do
    s=$(state "$1")
    case "$s" in succeeded|failed|killed|worker_failed|unschedulable) echo "$s"; return;; esac
    # A job that never appears was not submitted.
    if [ -z "$s" ]; then missing=$((missing + 1)); [ $missing -ge 5 ] && { echo missing; return; }; else missing=0; fi
    sleep 60
  done
}
urls() { iris endpoints list "$1" 2>/dev/null | awk -v r="$1" 'index($1, r) > 0 {print $4}' | grep -E '^https?://' | paste -sd, -; }

if [ "$train_job" != - ]; then
  s=$(wait_job "$train_job"); log "train $s"
  [ "$s" = succeeded ] || exit 1
fi

cd "$WT"
for attempt in 1 2; do
  job=lrsweep-export-$id-a$attempt
  iris job run --no-wait --target-cluster $CL --priority interactive --cpu 8 --memory $mem --enable-extra-resources \
    --job-name $job -- python -m scratch_sfc.export_hf $w $ckpt $hf \
    --tokenizer s3://marin-us-east-02a/marin/grug_sft/tokenizer/2026.09.18 >/dev/null 2>&1
  s=$(wait_job $OWNER/$job); log "export attempt $attempt $s"
  [ "$s" = succeeded ] && break
done
[ "$s" = succeeded ] || exit 1

cd "$MAIN"
for r in 1 2; do
  flock -x "$LOCK" env PATH=$HOME/.local/bin:$PATH timeout 300 "$MAIN/.venv/bin/marin-serve" iris $hf --cluster marin \
    --gpu H100x1 --target-cluster $CL --priority interactive --vllm-source marin-fork --max-model-len 16384 \
    --dtype bfloat16 --max-num-batched-tokens 16384 --name lrs-$id-r$r --endpoint-name /serve/lrs-$id-r$r \
    --timeout-hours 3 --no-wait "--vllm-arg=--compilation-config=$COMP" "--vllm-arg=--max-num-seqs=256" >/dev/null 2>&1
done
for _ in $(seq 1 60); do
  u=$(urls /serve/lrs-$id-r)
  [ "$(echo "$u" | tr ',' '\n' | grep -c .)" -ge 2 ] && break
  sleep 60
done
[ -n "$u" ] || { log "no endpoints"; exit 1; }
log "endpoints up: $u"

cd "$WT"
for attempt in 1 2 3; do
  job=lrsweep-loss-$id-a$attempt
  iris job run --no-wait --target-cluster $CL --priority interactive --cpu 4 --memory 16g --enable-extra-resources \
    --job-name $job -- python -m scratch_lrsweep.score_loss --label $label --urls "$(urls /serve/lrs-$id-r)" \
    --docs s3://marin-us-east-02a/marin/experiments/pivot-ablation/loss-eval/docs_v2.jsonl \
    --tokenizer s3://marin-us-east-02a/marin/grug_sft/tokenizer/2026.09.18/tokenizer.json \
    --out $OUT/loss-eval --concurrency 16 >/dev/null 2>&1
  s=$(wait_job $OWNER/$job); log "loss attempt $attempt $s"
  [ "$s" = succeeded ] && break
  sleep 120
done
for r in 1 2; do iris job cancel $OWNER/lrs-$id-r$r >/dev/null 2>&1; done
log "done ($s), servers cancelled"
