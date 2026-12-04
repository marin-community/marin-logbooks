#!/bin/bash
set -eu -o pipefail
set +x
: "${DAYTONA_DATA_API_KEY:?Supply the Daytona data key}"
a="$PWD/artifacts/issue-12757/adapter"
export PYTHONPATH="$a/vendor/harbor/src:$a/lib/taskcompendium/src:$a/lib/verifyit/src:$a/lib/shellbox/src:$a/lib/rigging/src"
exec python artifacts/issue-12757/exact-a-pilot/reconcile_interrupted.py "$@"
