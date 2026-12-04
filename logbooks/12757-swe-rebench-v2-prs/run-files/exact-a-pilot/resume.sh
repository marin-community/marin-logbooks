#!/bin/bash
set -euo pipefail
base=artifacts/issue-12757/exact-a-pilot
exec >> "$base/dispatch-2.log" 2>&1
# Keep the dashboard available on either normal completion or a provider error.
trap 'python logbooks/12757-swe-rebench-v2-prs/summarize_exact_a.py' EXIT
bash "$base/launch.sh" --concurrency 4
