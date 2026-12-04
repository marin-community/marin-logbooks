#!/bin/bash
set -euo pipefail
base=artifacts/issue-12757/exact-a-pilot
exec >> "$base/dispatch-one-cpu.log" 2>&1
bash "$base/launch.sh" --one-cpu-audit --concurrency 8
