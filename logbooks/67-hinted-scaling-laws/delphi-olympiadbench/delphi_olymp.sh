#!/bin/bash
# Usage: delphi_olymp.sh <label> <hf repo> <tp> <replicas> <memory>
# Hinted OlympiadBench (PR #12569 requests, the Mix25 protocol) on one Delphi rung, on cw-rno2a at production.
set -u
SP=/tmp/claude-1000/-home-exedev-src-marin-marin--claude-worktrees-bridge-cse-01LHiaX399NAxUrJQwYxALjw/a70df76a-4293-52fc-9fbf-7ef4420345ce/scratchpad
LOCK2=$SP/iris.lock LOCK=$SP/serve.lock
label=$1 repo=$2 tp=$3 reps=$4 mem=$5
M=/home/exedev/src/marin/marin/.claude/worktrees/bridge-cse_01LHiaX29vi4JWqbQJ4B7j4z
EW=/home/exedev/src/marin/marin/.claude/worktrees/pivot-eval-12857
set -a; source /home/exedev/src/marin/marin/.env 2>/dev/null; set +a; unset MARIN_PREFIX
export IRIS_USER=dml USER=dml LOGNAME=dml WANDB_ENTITY=marin-community
IRIS="flock -x $LOCK2 $M/.venv/bin/iris"; CL=cw-rno2a; PRIO=production
H=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws; O=$H/delphi-olympiadbench
REQ=$H/mix25-olympiadbench/inputs/requests.json.gz
L=delphi_$label p=delphi-olh-$label
state() { timeout 100 $IRIS --cluster=marin job list --prefix "$1" --limit 30 2>/dev/null | awk -v j="$1" '$1==j {print $2}' | head -1; }
wait_job() { while true; do s=$(state "$1"); case "$s" in succeeded|failed|killed|worker_failed) echo "$s"; return;; esac; sleep 60; done; }
log() { echo "$(date -u +%T) $L: $*"; }
rows() { (cd $M && flock -x $LOCK2 $M/.venv/bin/fsutil cat "$1" 2>/dev/null | tail -n +2 | wc -l); }
cd $M
extra=(); [ "$tp" != 1 ] && extra=(--tensor-parallel-size "$tp")
for r in $(seq 1 $reps); do
  s=$(state /dml/$p-r$r); { [ "$s" = running ] || [ "$s" = pending ]; } && continue
  flock -x "$LOCK" $M/.venv/bin/marin-serve iris "$repo" --cluster marin --gpu "H100x$tp" --target-cluster $CL --priority $PRIO \
    --max-model-len 4096 --dtype bfloat16 --max-num-batched-tokens 16384 --memory "$mem" --name "$p-r$r" \
    --endpoint-name "/serve/$p-r$r" --timeout-hours 8 --no-wait "${extra[@]}" "--vllm-arg=--max-num-seqs=1024" \
    > "$SP/logs/serve-$p-r$r.log" 2>&1
  log "submitted server r$r: $(grep -o '/dml/[^ ]*' "$SP/logs/serve-$p-r$r.log" | head -1)"
done
while true; do n=$(timeout 60 $IRIS --cluster marin endpoints list "/serve/$p-r" 2>/dev/null | grep -c "/serve/$p-r"); [ "$n" -ge $reps ] && break; sleep 60; done
urls=$(timeout 60 $IRIS --cluster marin endpoints list "/serve/$p-r" 2>/dev/null | awk -v r="/serve/$p-r" 'index($1, r) == 1 {print $4}' | paste -sd, -)
log "endpoints up: $n ($urls)"
run() { # name tag extra...
  local name=$1 tag=$2; shift 2
  cd $EW
  $IRIS --cluster=marin job run --no-wait --target-cluster $CL --priority $PRIO --cpu 8 --memory 24GB --enable-extra-resources \
    --job-name "$name" -e CW_KEY_ID "$CW_KEY_ID" -e CW_KEY_SECRET "$CW_KEY_SECRET" -- \
    python -m scratch_olymp.sample --label "$L" --urls "$urls" --requests "$REQ" --out $O --tag "$tag" --concurrency 64 "$@" >/dev/null 2>&1
  cd $M; log "$name $(wait_job /dml/$name)"
}
s=$(state /dml/$p-sample)
case "$s" in
  succeeded) ;;
  running|pending) log "$p-sample $(wait_job /dml/$p-sample)";;
  *) run $p-sample "";;
esac
[ "$(rows $O/$L.csv)" -lt 13818 ] && run $p-fill .fill --exclude $O/$L.csv
for r in $(seq 1 $reps); do $IRIS --cluster marin job cancel /dml/$p-r$r >/dev/null 2>&1; done
log "done ($(rows $O/$L.csv) main rows), servers cancelled"
