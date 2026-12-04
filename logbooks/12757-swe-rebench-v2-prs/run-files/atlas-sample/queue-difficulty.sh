#!/bin/bash
set -euo pipefail
set +x
root="$PWD"
panel="$root/artifacts/issue-12757/atlas-sample"
exec >> "$panel/difficulty-panel.log" 2>&1
python - <<'PY'
import os
import select
import subprocess
unit = "marin-12757-qualified-inventory.service"
pid = int(subprocess.check_output(["systemctl", "--user", "show", unit, "-p", "MainPID", "--value"]))
if pid:
    try:
        fd=os.pidfd_open(pid)
    except ProcessLookupError:
        pass
    else:
        try:
            select.select([fd], [], [])
        finally:
            os.close(fd)
PY

runtime="${VIRTUAL_ENV:?Activate the Marin environment}"
prefix=${SUPPLEMENT_OUTPUT_ROOT:?}
: "${CW_KEY_ID:?}" "${CW_KEY_SECRET:?}"
export CW_KEY_ID CW_KEY_SECRET
UV_PROJECT_ENVIRONMENT="$runtime" uv run --no-sync fsutil cp "$prefix/difficulty-materialization-v1/summary.json" "$panel/difficulty-materialization.json"
budget=$(python - <<'BUDGET'
from pathlib import Path
import json
p=Path("artifacts/issue-12757/atlas-sample")
read=lambda f:json.loads(f.read_bytes())
inventory,=read(p/"final-inventory.json")
assert inventory["sample_seed"]==0 and inventory["sample_size"]==len(read(p/"final-sample-ids.json"))==100
diag=read(p/"difficulty-materialization.json")
assert diag["stop"]=="finished" and len(diag["completed"])==3 and all(r["state"]=="materialized" for r in diag["completed"])
dispatch=read(p/"control-checkpoint.json")["dispatch"]
assert not dispatch["in_flight"] and not dispatch["queued_eligible"] and not dispatch["waiting"]
controls=list((p/"replay").glob("p*"))
assert len(controls)==dispatch["completed_controls"]
charged=sum(read(d/"record.json")["reserved_elapsed_seconds"] for d in controls)
charged+=sum(read(f)["reserved_elapsed_seconds"] for f in (p/"lighthouse-deadline").glob("p*/record.json"))
charged+=sum(read(f)["elapsed_seconds"] for f in p.glob("staging-sandbox*.json"))
assert abs(charged-dispatch["charged_upper_hours"]*3600)<1
charged+=read(p/"agent-smoke/result.json")["wall_seconds"]
remaining=int(96*3600-charged-300)
assert remaining>=154*60, "Insufficient remaining allowance to reserve one provider TTL"
print(remaining)
BUDGET
)
: "${GLM_BULK_TOKEN:?}"
: "${DAYTONA_DATA_API_KEY:?}"
export DAYTONA_DATA_API_KEY GLM_BULK_TOKEN
cd "$panel/difficulty-panel"
"$runtime/bin/iris" --config "$root/lib/iris/config/marin.yaml" job run --job-name supplement-12757-difficulty-panel-v1 --target-cluster "${REVIEW_CLUSTER:?}" --no-sync --no-wait --max-retries 0 --enable-extra-resources --cpu 3 --memory 16GB --disk 60GB --timeout 86400 --secret-behavior isolate --secret CW_KEY_ID env:CW_KEY_ID --secret CW_KEY_SECRET env:CW_KEY_SECRET --secret GLM_BULK_TOKEN env:GLM_BULK_TOKEN --secret DAYTONA_DATA_API_KEY env:DAYTONA_DATA_API_KEY -e PANEL_PHASE full -e PANEL_BUDGET_SECONDS "$budget" -e SUPPLEMENT_OUTPUT_ROOT "${SUPPLEMENT_OUTPUT_ROOT:?}" -e REVIEW_CLUSTER "${REVIEW_CLUSTER:?}" -- bash run.sh
"$runtime/bin/iris" --config "$root/lib/iris/config/marin.yaml" job wait "${IRIS_JOB_USER:?}"/supplement-12757-difficulty-panel-v1
cd "$root"
UV_PROJECT_ENVIRONMENT="$runtime" uv run --no-sync fsutil cp "$prefix/difficulty-panel-v1/summary.json" "$panel/difficulty-panel-summary.json"
