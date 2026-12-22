#!/bin/zsh
# Move the Inkling fleet onto the once-per-completion tool-parser plugin, one
# replica at a time.
#
# Usage: migrate_replicas.zsh
#
# Each replica is cancelled and resubmitted with --plugin-tools; the loop waits
# until its endpoint re-registers before touching the next one, so the sweep
# keeps most of its capacity throughout. Replica r11 already runs the plugin and
# is skipped. After the loop the sweep roots are resubmitted from a fresh count
# so every client picks up the new ports.
set -uo pipefail

set -a
source ~/Documents/secrets.env
set +a
unset WANDB_API_KEY HF_TOKEN HF_WRITE_TOKEN RIGGING_SECRETS_DIR

cd ~/Documents/marin-logbooks-openenv-bringup
iris() { uv run iris --cluster=marin "$@"; }

wait_for_endpoint() {
  local replica=$1
  local deadline=$(( $(date +%s) + 3600 ))
  while (( $(date +%s) < deadline )); do
    if iris endpoints list /serve/inkling 2>/dev/null | grep -q "^/serve/inkling-$replica "; then
      return 0
    fi
    sleep 60
  done
  return 1
}

for replica in r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10; do
  echo "$(date -u +%H:%M:%SZ) migrating $replica"
  iris job cancel "/benfeuer/inkling-$replica" > /dev/null 2>&1 || true
  sleep 4
  uv run python -m experiments.openenv_bringup.phase2_models --model inkling --plugin-tools \
    --instances 1 --endpoint "/serve/inkling-$replica" --name "inkling-$replica" > /dev/null 2>&1
  if wait_for_endpoint "$replica"; then
    echo "$(date -u +%H:%M:%SZ) $replica is serving with the plugin"
  else
    echo "$(date -u +%H:%M:%SZ) $replica did not register within an hour"
  fi
done

echo "$(date -u +%H:%M:%SZ) fleet migrated; resubmitting roots"
iris job run --target-cluster cw-rno2a --cpu 2 --memory 2g --priority interactive --timeout 900 \
  --secret-behavior isolate --secret-ref secret/tasks/users/me/hf-write \
  --tracking-category data-processing --description "Inkling count" \
  -- python -m experiments.openenv_bringup.count_manifests --prefix phase2/inkling-2-small-h100 2>&1 \
  | grep -aE '"env"|"total"' | sed 's/.*| //' > /private/var/folders/3g/pksxg6gs6l91cs73d4c9pys00000gn/T/opencode/inkling-supervisor/counts.json || true
EXCLUDE_REPLICAS="" zsh experiments/openenv_bringup/submit_inkling_roots.zsh \
  /private/var/folders/3g/pksxg6gs6l91cs73d4c9pys00000gn/T/opencode/inkling-supervisor/counts.json 2>&1 \
  | grep -aE "Job submitted|Error"
