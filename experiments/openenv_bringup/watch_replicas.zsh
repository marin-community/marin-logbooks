#!/bin/zsh
# Watch every replica and capture the first freeze with full evidence.
#
# Usage: watch_replicas.zsh <mapping-file> [stale-seconds] [poll-seconds]
#
# The mapping file has one "job task-path" pair per line, for example
# "inkling-r4 /benfeuer/inkling-r4/inference-worker-<hash>-0/0". vLLM logs
# "Avg generation throughput" every 10 seconds whether or not requests are
# running, so a silent line means the engine loop stopped. The watcher captures
# the frozen replica and exits, so the calling agent wakes at the freeze instead
# of after the restart that erases the evidence.
set -euo pipefail

set -a
source ~/Documents/secrets.env
set +a
unset WANDB_API_KEY HF_TOKEN HF_WRITE_TOKEN RIGGING_SECRETS_DIR

mapping=$1
stale_seconds=${2:-600}
poll_seconds=${3:-300}

cd ~/Documents/marin-logbooks-openenv-bringup

while true; do
  while read -r job task_path; do
    [[ -z $job ]] && continue
    stamp=$(uv run iris --cluster=marin job logs "/benfeuer/$job" 2>/dev/null \
      | grep -a "Avg generation throughput" | tail -1 \
      | grep -oE "[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}" | tail -1)
    if [[ -z $stamp ]]; then
      echo "$(date -u +%H:%M:%SZ) $job no engine stats yet"
      continue
    fi
    last=$(date -u -j -f "%m-%d %H:%M:%S" "$stamp" +%s)
    age=$(( $(date -u +%s) - last ))
    echo "$(date -u +%H:%M:%SZ) $job silent ${age}s (last $stamp)"
    if (( age > stale_seconds )); then
      echo "$job silent for $age s; capturing"
      zsh experiments/openenv_bringup/capture_freeze.zsh "$task_path"
      exit 0
    fi
  done < "$mapping"
  sleep "$poll_seconds"
done
