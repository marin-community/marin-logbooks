#!/bin/bash
set -euo pipefail
base=artifacts/issue-12757/exact-a-pilot
exec >> "$base/one-cpu-summary.log" 2>&1
# Wait for the dispatcher to finish writing its last teardown and control record.
exec 9<"$base/replay/lock"
flock --shared 9
for delay in 0 30 120 300; do
  sleep "$delay"
  if bash "$base/matched-usage.sh" on; then
    exec python logbooks/12757-swe-rebench-v2-prs/compare_one_cpu.py
  fi
done
exit 1
