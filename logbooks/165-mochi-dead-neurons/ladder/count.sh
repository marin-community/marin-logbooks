#!/usr/bin/env bash
set -euo pipefail
: "${IRIS_USER:?Set your Iris user}"
DN=$(cd "$(dirname "$0")" && pwd)
uv run --no-sync iris --cluster=marin job run --no-wait --job-name "$2" --priority batch --target-cluster cw-us-east-02a --region us-east-02a --cpu 16 --memory 64GB --enable-extra-resources --timeout 5400 --secret-behavior isolate --tracking-category evaluation --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/165 --description "Count low-norm routed units and their persistence in all d2048 $1 banks, retaining only summaries" -e OPENBLAS_NUM_THREADS 1 -- python -c "$(cat "$DN/count.py")" "$1"
