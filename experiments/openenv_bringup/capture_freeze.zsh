#!/bin/zsh
# Capture evidence from an Inkling serving worker before it is restarted.
#
# Usage: capture_freeze.zsh /benfeuer/inkling-r4/inference-worker-<hash>-0/0 [output-dir]
#
# A wedged replica keeps serving its port while the engine stops emitting its
# every-10-second stats line, its metrics endpoint times out, and requests stay
# resident. Process states and kernel wait channels distinguish a blocked engine
# (all TP workers in uninterruptible write or futex waits) from a slow one, and
# none of this survives a restart. The healthy baseline is TP workers in R and
# EngineCore in S.
set -euo pipefail

set -a
source ~/Documents/secrets.env
set +a
unset WANDB_API_KEY HF_TOKEN HF_WRITE_TOKEN RIGGING_SECRETS_DIR

task_path=$1
out_dir=${2:-/private/var/folders/3g/pksxg6gs6l91cs73d4c9pys00000gn/T/opencode}
stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="$out_dir/freeze-$stamp"
mkdir -p "$out"
job_path=${task_path%/*}
job_path=${job_path%/*}

cd ~/Documents/marin-logbooks-openenv-bringup
echo "capturing $task_path into $out"

uv run iris --cluster=marin task exec "$task_path" -- sh -c '
  date -u
  echo "== engines"
  for p in /proc/[0-9]*/status; do
    pid=${p#/proc/}; pid=${pid%/status}
    cmd=$(tr "\000" " " < /proc/$pid/cmdline 2>/dev/null | cut -c1-40)
    case "$cmd" in
      *VLLM*)
        echo "pid=$pid cmd=$cmd $(grep -m1 "^State:" $p) $(grep -m1 "^Threads:" $p) wchan=$(cat /proc/$pid/wchan 2>/dev/null) syscall=$(cat /proc/$pid/syscall 2>/dev/null | cut -c1-40) stdout=$(readlink /proc/$pid/fd/1 2>/dev/null)"
        for t in /proc/$pid/task/*; do cat $t/wchan 2>/dev/null; echo; done | sort | uniq -c | sort -rn | head -4 | sed "s/^/    thread-wchan /"
        ;;
    esac
  done
  echo "== gpu"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader 2>&1
  nvidia-smi -q -d XID 2>&1 | grep -i -A2 "xid" | head -12
  echo "== deaths"
  for p in /proc/[0-9]*/status; do
    pid=${p#/proc/}; pid=${pid%/status}
    ppid=$(grep -m1 "^PPid:" $p | tr -dc "0-9")
    cmd=$(tr "\000" " " < /proc/$pid/cmdline 2>/dev/null | cut -c1-40)
    case "$cmd" in *vllm*) echo "apiserver=$pid ppid=$ppid cmd=$cmd";; esac
  done
' > "$out/container.txt" 2>&1

# py-spy works on the vLLM EngineCore and API server; dump both while frozen.
api_pid=$(grep -a "^apiserver=" "$out/container.txt" | head -1 | cut -d= -f2 | cut -d' ' -f1)
engine_pid=$(grep -a "cmd=VLLM::EngineCore" "$out/container.txt" | head -1 | cut -d= -f2 | cut -d' ' -f1)
for pid in ${api_pid:-} ${engine_pid:-}; do
  [[ -z $pid ]] && continue
  uv run iris --cluster=marin task exec "$task_path" -- sh -c \
    "/app/.venv/bin/uv tool run py-spy dump --pid $pid --nonblocking 2>&1 | head -60" \
    > "$out/pyspy-$pid.txt" 2>&1 || true
done

uv run iris --cluster=marin job logs "$job_path" 2>/dev/null | tail -40 > "$out/log-tail.txt" 2>&1 || true
uv run iris --cluster=marin process profile threads -t "$task_path" --native -d 5 -o "$out/threads.txt" > /dev/null 2>&1 || true

echo "wrote $out"
