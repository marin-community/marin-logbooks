#!/bin/bash
set -euo pipefail
set +x
a="$PWD/artifacts/issue-12757/adapter"
base=artifacts/issue-12757/atlas-sample
script=logbooks/12757-swe-rebench-v2-prs/replay_atlas_sample.py
if [[ "${1:-}" == "--fill-open-slots" ]]; then
    script="$base/fill-open-slots.py"
    exec >> "$base/additional-controls.log" 2>&1
else
    exec >> "$base/dispatch.log" 2>&1
fi
exec 9>"$base/handoff.lock"
flock -x 9
: "${DAYTONA_DATA_API_KEY:?Supply the Daytona data key}"
export PYTHONPATH="$PWD/logbooks/12757-swe-rebench-v2-prs:$a/vendor/harbor/src:$a/lib/taskcompendium/src:$a/lib/verifyit/src:$a/lib/shellbox/src:$a/lib/rigging/src"
exec python "$script"
