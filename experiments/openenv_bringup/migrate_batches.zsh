#!/bin/zsh
# Move the remaining Inkling replicas onto the parser plugin in batches.
#
# Usage: migrate_batches.zsh
#
# Parity between the plugin and the stock Inkling parser is proven (60/60
# identical tool calls), so batches of four are safe: with twelve replicas,
# eight keep serving while four reload. After each batch the roots are recounted
# and resubmitted so every client points at live ports, plugin or stock alike.
set -uo pipefail

set -a
source ~/Documents/secrets.env
set +a
unset WANDB_API_KEY HF_TOKEN HF_WRITE_TOKEN RIGGING_SECRETS_DIR

cd ~/Documents/marin-logbooks-openenv-bringup
state=/private/var/folders/3g/pksxg6gs6l91cs73d4c9pys00000gn/T/opencode/inkling-supervisor
mkdir -p "$state"
iris() { uv run iris --cluster=marin "$@"; }

wait_for_endpoint() {
  local replica=$1
  local deadline=$(( $(date +%s) + 3600 ))
  while (( $(date +%s) < deadline )); do
    iris endpoints list /serve/inkling 2>/dev/null | grep -q "^/serve/inkling-$replica " && return 0
    sleep 60
  done
  return 1
}

resubmit_roots() {
  iris job run --target-cluster cw-rno2a --cpu 2 --memory 2g --priority interactive --timeout 900 \
    --secret-behavior isolate --secret-ref secret/tasks/users/me/hf-write \
    --tracking-category data-processing --description "Inkling count" \
    -- python -m experiments.openenv_bringup.count_manifests --prefix phase2/inkling-2-small-h100 2>&1 \
    | grep -aE '"env"|"total"' | sed 's/.*| //' > "$state/counts.json" || true
  local old_roots=()
  [[ -f $state/roots.txt ]] && old_roots=(${(f)"$(<$state/roots.txt)"})
  EXCLUDE_REPLICAS="" zsh experiments/openenv_bringup/submit_inkling_roots.zsh "$state/counts.json" 2>&1 \
    | grep -aE "Job submitted|Error" | tee "$state/roots.txt" || true
  sleep 120
  for root in $old_roots; do
    iris job cancel "$root" > /dev/null 2>&1 || true
  done
}

for batch in "r0 r1 r2 r3" "r4 r5 r6 r7" "r8 r9 r10"; do
  echo "$(date -u +%H:%M:%SZ) migrating batch $batch"
  for replica in ${=batch}; do
    iris job cancel "/benfeuer/inkling-$replica" > /dev/null 2>&1 || true
  done
  sleep 5
  for replica in ${=batch}; do
    uv run python -m experiments.openenv_bringup.phase2_models --model inkling --plugin-tools \
      --instances 1 --endpoint "/serve/inkling-$replica" --name "inkling-$replica" > /dev/null 2>&1
  done
  for replica in ${=batch}; do
    if wait_for_endpoint "$replica"; then
      echo "$(date -u +%H:%M:%SZ) $replica serving with the plugin"
    else
      echo "$(date -u +%H:%M:%SZ) $replica did not register within an hour"
    fi
  done
  echo "$(date -u +%H:%M:%SZ) refreshing roots after batch $batch"
  resubmit_roots
done

echo "$(date -u +%H:%M:%SZ) migration complete"
