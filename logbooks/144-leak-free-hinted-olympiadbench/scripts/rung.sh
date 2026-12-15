#!/bin/bash
# Usage: rung.sh <family> <label> <model> <gpus per replica> <replicas> <memory> [extra marin-serve args...]
# Rerun the changed hinted OlympiadBench prompts (protocol 2026.12.12) on one model, cw-rno2a production.
set -u
SP=/tmp/claude-1000/-home-exedev-src-marin-marin--claude-worktrees-bridge-cse-01LHiaX399NAxUrJQwYxALjw/a70df76a-4293-52fc-9fbf-7ef4420345ce/scratchpad
R=/home/exedev/src/marin/marin/.claude/worktrees/hinted-olymp-rerun
LOCK2=$SP/iris.lock LOCK=$SP/serve.lock
family=$1 label=$2 model=$3 tp=$4 reps=$5 mem=$6; shift 6
export PATH=$HOME/.local/bin:$PATH USER=dml LOGNAME=dml WANDB_ENTITY=marin-community
source $SP/cwcreds.sh
IRIS="flock -x $LOCK2 $R/.venv/bin/iris"; CL=${CL:-cw-rno2a}; PRIO=production
V=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2; O=$V/$family
REQ=$V/inputs/requests_changed.json.gz; NEED=5477
p=olv2-$(echo "$label" | tr '_' '-')
state() { timeout 100 $IRIS --cluster=marin job list --prefix "$1" --limit 30 2>/dev/null | awk -v j="$1" '$1==j {print $2}' | head -1; }
wait_job() { while true; do s=$(state "$1"); case "$s" in succeeded|failed|killed|worker_failed) echo "$s"; return;; esac; sleep 60; done; }
log() { echo "$(date -u +%T) $label: $*"; }
csvs() { (cd $R && flock -x $LOCK2 $R/.venv/bin/fsutil ls $O/ 2>/dev/null | grep -E "^$label(\.[a-z0-9]+)?\.csv$" | sed "s#^#$O/#"); }
rows() { # total rows over every pass's CSV for this label
  local total=0 f n
  for f in $(csvs); do
    (cd $R && flock -x $LOCK2 $R/.venv/bin/fsutil cp "$f" $SP/v2/.rows.$label.csv >/dev/null 2>&1) && n=$(tail -n +2 $SP/v2/.rows.$label.csv | wc -l) && total=$((total + n))
  done
  echo $total
}
cd $R
tpargs=(); [ "$tp" != 1 ] && tpargs=(--tensor-parallel-size "$tp")
for r in $(seq 1 $reps); do
  exec 9>"$LOCK"; flock -x 9
  s=$(state /dml/$p-r$r); { [ "$s" = running ] || [ "$s" = pending ]; } && { flock -u 9; continue; }
  $R/.venv/bin/marin-serve iris "$model" --cluster marin --gpu "H100x$tp" --target-cluster $CL --priority $PRIO \
    --max-model-len 4096 --dtype bfloat16 --max-num-batched-tokens 16384 --memory "$mem" --name "$p-r$r" \
    --endpoint-name "/serve/$p-r$r" --timeout-hours 8 --no-wait "${tpargs[@]}" "--vllm-arg=--max-num-seqs=1024" "$@" \
    > "$SP/v2/logs/serve-$p-r$r.log" 2>&1
  log "submitted server r$r (exit $?)"; flock -u 9
done
while true; do n=$(timeout 60 $IRIS --cluster marin endpoints list "/serve/$p-r" 2>/dev/null | grep -c "/serve/$p-r"); [ "$n" -ge $reps ] && break; sleep 60; done
urls=$(timeout 60 $IRIS --cluster marin endpoints list "/serve/$p-r" 2>/dev/null | awk -v r="/serve/$p-r" 'index($1, r) == 1 {print $4}' | paste -sd, -)
log "endpoints up: $n ($urls)"
run() { # name tag extra...
  local name=$1 tag=$2; shift 2
  $IRIS --cluster=marin job run --no-wait --target-cluster $CL --priority $PRIO --cpu 8 --memory 64GB --enable-extra-resources \
    --secret-behavior isolate --job-name "$name" -- \
    python -m scratch_olymp.sample --label "$label" --urls "$urls" --requests "$REQ" --out $O --tag "$tag" --concurrency 64 "$@" \
    > "$SP/v2/logs/job-$name.log" 2>&1
  log "$name $(wait_job /dml/$name)"
}
# Let a sampler started by an earlier driver finish, then run resume passes until every prompt has a row.
for old in sample fill; do s=$(state /dml/$p-$old); { [ "$s" = running ] || [ "$s" = pending ]; } && log "$p-$old $(wait_job /dml/$p-$old)"; done
pass=0; got=$(rows)
while [ "$got" -lt $NEED ] && [ $pass -lt 8 ]; do
  pass=$((pass + 1)); name=$p-s$pass
  s=$(state /dml/$name)
  case "$s" in
    running|pending) log "$name $(wait_job /dml/$name)";;
    "") ex=$(csvs | paste -sd' ' -); if [ -n "$ex" ]; then run $name .p$pass --exclude $ex; else run $name .p$pass; fi;;
  esac
  got=$(rows); log "pass $pass: $got of $NEED rows"
done
for r in $(seq 1 $reps); do $IRIS --cluster marin job cancel /dml/$p-r$r >/dev/null 2>&1; done
log "done ($got of $NEED rows), servers cancelled"
