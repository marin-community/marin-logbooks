#!/bin/bash
set -euo pipefail
set +x
root="$PWD"
folder="$root/artifacts/issue-12757/atlas-sample/agent-smoke"
: "${CW_KEY_ID:?}" "${CW_KEY_SECRET:?}"
export CW_KEY_ID CW_KEY_SECRET
: "${GLM_BULK_TOKEN:?}"
: "${DAYTONA_DATA_API_KEY:?}"
export GLM_BULK_TOKEN DAYTONA_DATA_API_KEY
cd "$folder"
sha=$(sha256sum geopy.tar.gz | cut -d' ' -f1)
iris --config "$root/lib/iris/config/marin.yaml" job run --job-name supplement-12757-geopy-smoke-v1 --target-cluster "${REVIEW_CLUSTER:?}" --no-sync --no-wait --max-retries 0 --enable-extra-resources --cpu 2 --memory 8GB --disk 40GB --timeout 14400 --secret-behavior isolate --secret CW_KEY_ID env:CW_KEY_ID --secret CW_KEY_SECRET env:CW_KEY_SECRET --secret GLM_BULK_TOKEN env:GLM_BULK_TOKEN --secret DAYTONA_DATA_API_KEY env:DAYTONA_DATA_API_KEY -e GEOPY_SHA256 "$sha" -e SUPPLEMENT_OUTPUT_ROOT "${SUPPLEMENT_OUTPUT_ROOT:?}" -e REVIEW_CLUSTER "${REVIEW_CLUSTER:?}" -- bash remote.sh
