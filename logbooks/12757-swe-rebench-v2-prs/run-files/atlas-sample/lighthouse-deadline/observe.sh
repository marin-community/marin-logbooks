#!/bin/bash
set -euo pipefail
set +x
folder=artifacts/issue-12757/atlas-sample/lighthouse-deadline
exec >> "$folder/observation.log" 2>&1
: "${DAYTONA_DATA_API_KEY:?Supply the Daytona data key}"
a="$PWD/artifacts/issue-12757/adapter"
export PYTHONPATH="$PWD/logbooks/12757-swe-rebench-v2-prs:$a/vendor/harbor/src:$a/lib/taskcompendium/src:$a/lib/verifyit/src:$a/lib/shellbox/src:$a/lib/rigging/src"
exec python "$folder/observe.py"
