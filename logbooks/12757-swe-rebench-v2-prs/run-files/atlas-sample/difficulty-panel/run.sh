#!/bin/bash
set -euo pipefail
bundle_dir="$PWD"
revision=8a628d6e192db35fb2fee335174d29b5e940259f
mkdir -p /tmp/issue12757-code
curl --fail --silent --show-error --location --retry 2 "https://codeload.github.com/marin-community/marin/tar.gz/$revision" | tar -xz --strip-components=1 -C /tmp/issue12757-code
cd /tmp/issue12757-code
export PYTHONPATH="$PWD"

prefix=${SUPPLEMENT_OUTPUT_ROOT:?}
if [[ "$PANEL_PHASE" == diagnostic ]]; then
    args=(--prepare-only --inventory "$prefix/inventory-diagnostic-v1" --output "$prefix/difficulty-materialization-v1")
else
    [[ "$PANEL_PHASE" == full ]]
    args=(--inventory "$prefix/inventory-v1" --output "$prefix/difficulty-panel-v1")
fi
exec uv run --frozen --prerelease allow --package marin-core --extra cpu --with-editable './vendor/harbor[runtime]' python "$bundle_dir/run_atlas_difficulty.py" --budget-seconds "$PANEL_BUDGET_SECONDS" --smoke "$prefix/agent-smoke" --smoke-bundle "$bundle_dir/geopy.tar.gz" "${args[@]}"
