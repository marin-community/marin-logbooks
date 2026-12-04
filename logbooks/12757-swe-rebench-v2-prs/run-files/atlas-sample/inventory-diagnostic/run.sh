#!/bin/bash
set -euo pipefail
bundle_dir="$PWD"
revision=8a628d6e192db35fb2fee335174d29b5e940259f
mkdir -p /tmp/issue12757-code
curl --fail --silent --show-error --location --retry 2 "https://codeload.github.com/marin-community/marin/tar.gz/$revision" | tar -xz --strip-components=1 -C /tmp/issue12757-code
cd /tmp/issue12757-code
export PYTHONPATH="$PWD"
exec uv run --frozen --prerelease allow --package marin-core --extra cpu --with-editable './vendor/harbor[runtime]' python "$bundle_dir/inventory_atlas_sample.py" "$bundle_dir/inputs.jsonl.gz" "${SUPPLEMENT_OUTPUT_ROOT:?}/inventory-diagnostic-v1"
