#!/bin/zsh
# Submit the Inkling-2-Small-H100 sweep roots against the current replica URLs.
#
# Usage: submit_inkling_roots.zsh [counts.json]
#
# Replica service ports are re-allocated whenever a replica task restarts, so the
# twelve base URLs are read from the controller immediately before submit and
# every worker also receives the full list as failover candidates. When a counts
# file is passed (one {"env": ..., "episodes": ...} JSON object per line, as
# printed by count_manifests), each root resumes at the uploaded episode count.
set -euo pipefail

set -a
source ~/Documents/secrets.env
set +a
unset WANDB_API_KEY HF_TOKEN HF_WRITE_TOKEN RIGGING_SECRETS_DIR

cd ~/Documents/marin-logbooks-openenv-bringup

counts_file=${1:-}
typeset -A uploaded
if [[ -n $counts_file ]]; then
  while IFS=$'\t' read -r env count; do
    uploaded[$env]=$count
  done < <(python3 - "$counts_file" <<'PY'
import json
import sys

for line in open(sys.argv[1]):
    line = line.strip()
    if not line.startswith("{"):
        continue
    record = json.loads(line)
    if "env" in record and "episodes" in record:
        print(f"{record['env']}\t{record['episodes']}")
PY
)
fi

# A marker file stops the supervisor's periodic resubmits without touching the
# supervisor process, which must keep running through teardown.
pause_marker=${PAUSE_ROOT_SUBMIT:-/private/var/folders/3g/pksxg6gs6l91cs73d4c9pys00000gn/T/opencode/inkling-supervisor/pause-submits}
if [[ -f $pause_marker ]]; then
  echo "root submission paused by $pause_marker"
  exit 0
fi

rows=(${(f)"$(uv run iris --cluster=marin endpoints list /serve/inkling 2>/dev/null | awk '$1 ~ /^\/serve\/inkling-r[0-9]+$/ {print $1, $4}')"})
if (( ${#rows} < 4 )); then
  echo "need at least 4 replica endpoints to keep the sweep running, got ${#rows}" >&2
  exit 1
fi

typeset -A address
for row in $rows; do
  address[${row%% *}]=${row##* }
done
exclude=(${(s:,:)${EXCLUDE_REPLICAS:-11}})
urls=()
for index in {0..11}; do
  (( ${exclude[(I)$index]} )) && continue
  url=${address[/serve/inkling-r$index]:-}
  [[ -z $url ]] && continue
  urls+=("${url%/}/v1")
done

url_list=${(j:,:)urls}
echo "replica urls: $url_list"

target=5000
# USER 2026-12-21 15:30: ortools episodes are slow (~37/h) and may stop short.
# Once every other environment has reached its goal, stop submitting ortools
# roots and let the in-flight episodes finish; the final count is recorded for
# STATUS, the logbook issue and the HF manifest.
ortools_may_stop=${ORTOOLS_MAY_STOP:-1}
others_done=0
if (( ortools_may_stop )); then
  others_done=1
  for goal in "data_analysis_env 5000" "finqa_env 5000" "sql_optim_env 5000" "calendar_env 5000" "agent_world_model_env 5000" "kernrl-a 2500" "kernrl-b 2500"; do
    env=${goal%% *}; want=${goal##* }
    (( ${uploaded[$env]:-0} >= want )) || others_done=0
  done
  if (( others_done )); then
    echo "ortools stops at ${uploaded[ortools_env]:-0}: every other environment is complete"
    echo "ortools_final=${uploaded[ortools_env]:-0} $(date -u +%FT%TZ)" >> "${ORTOOLS_STOP_RECORD:-/private/var/folders/3g/pksxg6gs6l91cs73d4c9pys00000gn/T/opencode/inkling-supervisor/ortools-stop.txt}"
  fi
fi
MODEL='thinkingmachines/Inkling-2-Small@885d78bfca61a7e9a498e33cfa7ad35850533b8c'
SERV='inkling-2-small-h100 TP8x12 upstream-nightly-0.34.1rc1.dev13 cu132 kv-bf16 131k reasoning-xhigh'
PREFIX='phase2/inkling-2-small-h100'
COMMON=(--cluster=marin job run --no-wait --target-cluster cw-rno2a --priority interactive --timeout 86400
  --secret-behavior isolate --secret-ref secret/tasks/users/me/hf-write
  --include 'openenv_job_bundle/**' --tracking-category rl
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/156)

cpu() {
  local env=$1 turns=$2
  local start=${uploaded[$env]:-0}
  local episodes=$(( target - start ))
  if (( episodes <= 0 )); then
    echo "$env already at $start; skipping"
    return
  fi
  uv run iris "${COMMON[@]}" --cpu 16 --memory 48g --disk 50g --enable-extra-resources \
    --description "OpenEnv Inkling $env" \
    -- python -m experiments.openenv_bringup.phase2_env_job --env "$env" \
      --model "$MODEL" --api-model inkling-2-small --serving-config "$SERV" \
      --base-url "${urls[1]}" --base-urls "$url_list" \
      --episodes "$episodes" --start "$start" --workers 32 --servers 32 \
      --split train --reasoning-effort xhigh --max-turns "$turns" --max-tokens 8192 \
      --shard-size 100 --hf-prefix "$PREFIX" 2>&1 | grep -aE "Job submitted|Error" | tail -1
}

gpu() {
  local start=$1 manifest=$2
  uv run iris "${COMMON[@]}" --gpu H100x4 --enable-extra-resources --cpu 16 --memory 48g --disk 100g \
    --description "OpenEnv Inkling kernrl $start" \
    -- python -m experiments.openenv_bringup.phase2_env_job --env kernrl \
      --model "$MODEL" --api-model inkling-2-small --serving-config "$SERV" \
      --base-url "${urls[1]}" --base-urls "$url_list" \
      --episodes 2500 --start "$start" --workers 64 --servers 4 \
      --reasoning-effort xhigh --max-turns 2 --max-tokens 49152 \
      --concurrency-per-gpu 16 --shard-size 100 --manifest-name "$manifest" \
      --hf-prefix "$PREFIX" 2>&1 | grep -aE "Job submitted|Error" | tail -1
}

cpu data_analysis_env 20
cpu finqa_env 8
if (( others_done )); then
  echo "skipping ortools_env (stopping short at ${uploaded[ortools_env]:-0})"
else
  cpu ortools_env 5
fi
cpu sql_optim_env 3
cpu calendar_env 8
cpu agent_world_model_env 10
gpu 0 kernrl-a
gpu 2500 kernrl-b
