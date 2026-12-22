#!/bin/zsh
# Keep the Inkling sweep alive: restart wedged replicas, refresh root URLs.
#
# Usage: supervise_fleet.zsh [poll-seconds] [resubmit-every-seconds]
#
# Two things recur in this phase and they look alike from the engine log. A
# healthy replica with no clients is idle and also stops printing its stats
# line, so silence alone cannot mean "wedged"; an in-region probe of
# `/v1/models` distinguishes them (a healthy idle replica answers in
# milliseconds, a wedged one hangs or 504s). Every replica restart also
# re-allocates its service port, so roots holding old URLs fail over forever
# until they are resubmitted, which the supervisor does on a fixed cadence with
# a fresh episode count.
set -uo pipefail

set -a
source ~/Documents/secrets.env
set +a
unset WANDB_API_KEY HF_TOKEN HF_WRITE_TOKEN RIGGING_SECRETS_DIR

poll_seconds=${1:-600}
resubmit_every=${2:-2700}
state=/private/var/folders/3g/pksxg6gs6l91cs73d4c9pys00000gn/T/opencode/inkling-supervisor
mkdir -p "$state"
# r11 is the parity test replica and stays out of the supervised sweep.
skip=(${(s:,:)${SKIP_REPLICAS:-10,11}})

cd ~/Documents/marin-logbooks-openenv-bringup
iris() { uv run iris --cluster=marin "$@"; }

urls_file="$state/urls.txt"
probe_file="$state/probe.txt"
last_resubmit=$(date +%s)

probe_all() {
  iris endpoints list /serve/inkling 2>/dev/null \
    | awk '$1 ~ /^\/serve\/inkling-r[0-9]+$/ {print $1, $4}' | sort -V > "$urls_file"
  local args=()
  while read -r name address; do
    [[ -z $name ]] && continue
    args+=(--base-url "${address%/}/v1")
  done < "$urls_file"
  (( ${#args} == 0 )) && return 0
  iris job run --target-cluster cw-rno2a --cpu 2 --memory 2g --priority interactive --timeout 600 \
    --tracking-category data-processing --description "Inkling replica probe" \
    -- python -m experiments.openenv_bringup.probe_replicas --once "${args[@]}" 2>&1 \
    | sed 's/.*| //' | grep -aE "^[0-9]{2}:[0-9]{2}:[0-9]{2} r[0-9]+ " > "$probe_file" || true
}

while true; do
  probe_all
  echo "$(date -u +%H:%M:%SZ) probe results"
  cat "$probe_file"
  while read -r name address; do
    [[ -z $name ]] && continue
    replica=${name#/serve/inkling-}
    (( ${skip[(I)${replica#r}]} )) && continue
    url="${address%/}/v1"
    if grep -q " ${url} ok" "$probe_file"; then
      continue
    fi
    echo "$(date -u +%H:%M:%SZ) restarting $replica (probe failed for $url)"
    iris job cancel "/benfeuer/inkling-$replica" > /dev/null 2>&1 || true
    sleep 3
    uv run python -m experiments.openenv_bringup.phase2_models --model inkling --instances 1 \
      --endpoint "/serve/inkling-$replica" --name "inkling-$replica" >> "$state/restarts.log" 2>&1 || true
  done < "$urls_file"

  now=$(date +%s)
  if (( now - last_resubmit >= resubmit_every )); then
    echo "$(date -u +%H:%M:%SZ) recounting and resubmitting roots"
    iris job run --target-cluster cw-rno2a --cpu 2 --memory 2g --priority interactive --timeout 900 \
      --secret-behavior isolate --secret-ref secret/tasks/users/me/hf-write \
      --tracking-category data-processing --description "Inkling count" \
      -- python -m experiments.openenv_bringup.count_manifests --prefix phase2/inkling-2-small-h100 2>&1 \
      | grep -aE '"env"|"total"' | sed 's/.*| //' > "$state/counts.json" || true
    old_roots=()
    [[ -f $state/roots.txt ]] && old_roots=(${(f)"$(<$state/roots.txt)"})
    EXCLUDE_REPLICAS=${EXCLUDE_REPLICAS:-10,11} zsh experiments/openenv_bringup/submit_inkling_roots.zsh "$state/counts.json" 2>&1 \
      | grep -aE "Job submitted|Error" | tee "$state/roots.txt" || true
    sleep 120
    for root in $old_roots; do
      iris job cancel "$root" > /dev/null 2>&1 || true
    done
    last_resubmit=$(date +%s)
  fi
  sleep "$poll_seconds"
done
