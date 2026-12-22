#!/bin/zsh
# Watch one replica's engine log and capture evidence the moment it goes silent.
#
# Usage: watch_replica.zsh <job> <task-path> [stale-seconds] [poll-seconds]
#
# Example: watch_replica.zsh inkling-r4 \
#   /benfeuer/inkling-r4/inference-worker-<hash>-0/0 600 300
#
# vLLM logs "Avg generation throughput" every 10 seconds whether or not requests
# are running, so silence for several minutes means the engine loop stopped.
# The watcher exits as soon as it captures, so the calling agent is notified at
# the freeze instead of after the fact.
set -euo pipefail

set -a
source ~/Documents/secrets.env
set +a
unset WANDB_API_KEY HF_TOKEN HF_WRITE_TOKEN RIGGING_SECRETS_DIR

job=$1
task_path=$2
stale_seconds=${3:-600}
poll_seconds=${4:-300}

cd ~/Documents/marin-logbooks-openenv-bringup

while true; do
  stamp=$(uv run iris --cluster=marin job logs "/benfeuer/$job" 2>/dev/null \
    | grep -a "Avg generation throughput" | tail -1 \
    | grep -oE "[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}" | tail -1)
  if [[ -z $stamp ]]; then
    echo "$(date -u +%H:%M:%SZ) no engine stats yet"
  else
    last=$(date -u -j -f "%m-%d %H:%M:%S" "$stamp" +%s)
    age=$(( $(date -u +%s) - last ))
    echo "$(date -u +%H:%M:%SZ) last engine stats $age s ago ($stamp)"
    if (( age > stale_seconds )); then
      echo "engine silent for $age s; capturing"
      zsh experiments/openenv_bringup/capture_freeze.zsh "$task_path"
      exit 0
    fi
  fi
  sleep "$poll_seconds"
done
