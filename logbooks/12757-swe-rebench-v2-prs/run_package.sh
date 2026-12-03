#!/usr/bin/env bash
set -eu -o pipefail
adapter="$PWD/artifacts/issue-12757/adapter"
export PYTHONPATH="$adapter:$adapter/lib/taskcompendium/src:$adapter/lib/verifyit/src:$adapter/lib/rigging/src:$adapter/lib/shellbox/src:$adapter/lib/finestore/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" logbooks/12757-swe-rebench-v2-prs/package_pilot.py
