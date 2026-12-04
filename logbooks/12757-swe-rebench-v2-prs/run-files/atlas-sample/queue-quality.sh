#!/bin/bash
set -euo pipefail
set +x
root="$PWD"
panel="$root/artifacts/issue-12757/atlas-sample"
exec >> "$panel/quality-panel.log" 2>&1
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
test -s "$panel/reviewer-preflight.ok"
digest=$(python - <<'DIGEST'
from pathlib import Path
import hashlib,json
p=Path("artifacts/issue-12757/atlas-sample")
raw=(p/"final-inventory.json").read_bytes()
record,=json.loads(raw)
ids=json.loads((p/"final-sample-ids.json").read_bytes())
assert record["sample_size"]==100 and record["sample_seed"]==0 and len({r["task_id"] for r in ids})==100
print(hashlib.sha256(raw).hexdigest())
DIGEST
)
: "${CW_KEY_ID:?}" "${CW_KEY_SECRET:?}"
export CW_KEY_ID CW_KEY_SECRET
: "${HF_TOKEN:?}"
export HF_TOKEN
cd "$panel/quality-panel"
"$runtime/bin/iris" --config "$root/lib/iris/config/marin.yaml" job run --job-name supplement-12757-sample-qc-v1 --target-cluster "${REVIEW_CLUSTER:?}" --no-sync --no-wait --max-retries 0 --enable-extra-resources --cpu 4 --memory 32GB --disk 60GB --priority interactive --timeout 7200 --secret-behavior isolate --secret CW_KEY_ID env:CW_KEY_ID --secret CW_KEY_SECRET env:CW_KEY_SECRET --secret HF_TOKEN env:HF_TOKEN -e PANEL_PHASE full -e PANEL_DIGEST "$digest" -e SUPPLEMENT_OUTPUT_ROOT "${SUPPLEMENT_OUTPUT_ROOT:?}" -e REVIEW_CLUSTER "${REVIEW_CLUSTER:?}" -- bash run.sh
"$runtime/bin/iris" --config "$root/lib/iris/config/marin.yaml" job wait "${IRIS_JOB_USER:?}"/supplement-12757-sample-qc-v1
cd "$root"
UV_PROJECT_ENVIRONMENT="$runtime" uv run --no-sync fsutil ls "$prefix/sample-qc-v1/campaigns" > "$panel/qc-campaigns.txt"
