#!/bin/bash
set -euo pipefail
set +x
a="$PWD/artifacts/issue-12757/adapter"
base=artifacts/issue-12757/atlas-sample
exec >> "$base/staging.log" 2>&1
: "${DAYTONA_DATA_API_KEY:?Supply the Daytona data key}"
export PYTHONPATH="$PWD/logbooks/12757-swe-rebench-v2-prs:$a/vendor/harbor/src:$a/lib/taskcompendium/src:$a/lib/verifyit/src:$a/lib/shellbox/src:$a/lib/rigging/src"
exec python artifacts/issue-12757/atlas-sample/stage-missing.py
