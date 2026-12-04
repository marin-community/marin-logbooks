#!/bin/bash
set -euo pipefail
set +x
root="$PWD"
panel="$root/artifacts/issue-12757/atlas-sample"
exec >> "$panel/inventory-final.log" 2>&1
python - <<'PY'
import os
import select
import subprocess
unit = "marin-12757-expansion-wave2.service"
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
# Copy existing files without local decoding, hashing or compression.
python - <<'PY'
import json
import tarfile
import time
from pathlib import Path
root=Path("artifacts/issue-12757")
p=root/"atlas-sample"
ledger=json.loads((p/"qualification.json").read_bytes())
checkpoint=json.loads((p/"control-checkpoint.json").read_bytes())
dispatch=checkpoint["dispatch"]
assert ledger["counts"]==checkpoint["counts"]
assert not (dispatch["in_flight"] or dispatch["queued_eligible"] or dispatch["waiting"])
rows=ledger["candidates"]
if len(rows)<100:
    raise SystemExit(f"Seeded draw needs extension: {len(rows)} currently qualified")
with tarfile.open(p/"qualified-specs-v1.tar","x") as bundle:
    for key in ("qualification.json","control-checkpoint.json"):
        bundle.add(p/key)
    for row in rows:
        source=row["source"]
        assert source in ("exact-a-pilot","atlas-sample")
        profile="standard" if source=="exact-a-pilot" else "one"
        name=row["instance_id"]
        assert Path(name).name==name
        filename=root/source/"specs"/profile/(name+".json")
        bundle.add(filename)
        time.sleep(filename.stat().st_size/2_000_000)
PY
prefix=${SUPPLEMENT_OUTPUT_ROOT:?}
: "${CW_KEY_ID:?}" "${CW_KEY_SECRET:?}"
export CW_KEY_ID CW_KEY_SECRET
UV_PROJECT_ENVIRONMENT="$runtime" uv run --no-sync fsutil cp "$panel/qualified-specs-v1.tar" "$prefix/qualified-specs-v1.tar"
cd "$panel/inventory-final"
"$runtime/bin/iris" --config "$root/lib/iris/config/marin.yaml" job run --job-name supplement-12757-qualified-inventory-v1 --target-cluster "${REVIEW_CLUSTER:?}" --no-sync --no-wait --max-retries 0 --enable-extra-resources --cpu 1 --memory 8GB --disk 40GB --timeout 3600 --secret-behavior isolate --secret CW_KEY_ID env:CW_KEY_ID --secret CW_KEY_SECRET env:CW_KEY_SECRET -e SUPPLEMENT_OUTPUT_ROOT "${SUPPLEMENT_OUTPUT_ROOT:?}" -e REVIEW_CLUSTER "${REVIEW_CLUSTER:?}" -- bash run.sh
"$runtime/bin/iris" --config "$root/lib/iris/config/marin.yaml" job wait "${IRIS_JOB_USER:?}"/supplement-12757-qualified-inventory-v1
cd "$root"
UV_PROJECT_ENVIRONMENT="$runtime" uv run --no-sync fsutil cp "$prefix/inventory-v1/inventory.json" "$panel/final-inventory.json"
UV_PROJECT_ENVIRONMENT="$runtime" uv run --no-sync fsutil cp "$prefix/inventory-v1/sample-ids.json" "$panel/final-sample-ids.json"
python - <<'PY'
import json
from pathlib import Path
p=Path("artifacts/issue-12757/atlas-sample")
i,=json.loads((p/"final-inventory.json").read_bytes())
ids=json.loads((p/"final-sample-ids.json").read_bytes())
assert i["sample_seed"]==0 and i["sample_size"]==100 and len({r["task_id"] for r in ids})==100
print("Verified frozen 100-task panel", i["panel_sha256"], flush=True)
PY
