#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

weights_uri=$1
archive_uri=$2
copies=${3:-16}
concurrency=${4:-128}
cohort_dir=$(cd "$(dirname "$0")" && pwd)
cd "${IRIS_WORKDIR:-$PWD}"
stage=$(mktemp -d "$PWD/agentx-stage.XXXXXX")
export UV_PROJECT_ENVIRONMENT="$PWD/.agentx-benchmark-env"
uv sync --frozen --no-default-groups --no-python-downloads --python python3.12 \
    --package marin-core --package marin-levanter --extra gpu --extra serve

if [[ "$archive_uri" == s3://* || "$archive_uri" == gs://* ]]; then
    uv run --no-sync fsutil cp "$archive_uri" "$stage/workload.tar.zst"
else
    cp "$archive_uri" "$stage/workload.tar.zst"
fi
printf '%s  %s\n' 16b554c33632fe702852ccc2d4382f34733fad3fae394179b3e0932eec0b13f2 "$stage/workload.tar.zst" \
    | sha256sum --check --status
mkdir "$stage/bundle"
uv run --no-sync python - "$stage/workload.tar.zst" "$stage/bundle" <<'PYTHON'
import sys
import tarfile

import zstandard

archive_path, output_dir = sys.argv[1:]
with open(archive_path, "rb") as compressed:
    with zstandard.ZstdDecompressor().stream_reader(compressed) as decompressed:
        with tarfile.open(fileobj=decompressed, mode="r|") as archive:
            archive.extractall(output_dir, filter="data")
PYTHON

if [[ "$weights_uri" == hf://* ]]; then
    model_ref=${weights_uri#hf://}
    if [[ "$model_ref" != *@* ]]; then
        echo "A Hugging Face weights URI must include a pinned revision" >&2
        exit 2
    fi
    uv run --no-sync python - "${model_ref%@*}" "${model_ref##*@}" "$stage/weights" <<'PYTHON'
import re
import sys
import time

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

model_id, revision, output_dir = sys.argv[1:]
for attempt in range(3):
    try:
        snapshot_download(repo_id=model_id, revision=revision, local_dir=output_dir, token=False)
        break
    except (HfHubHTTPError, LocalEntryNotFoundError) as error:
        http_error = error.__cause__ if isinstance(error, LocalEntryNotFoundError) else error
        if not isinstance(http_error, HfHubHTTPError) or http_error.response.status_code != 429 or attempt == 2:
            raise
        headers = http_error.response.headers
        restart = re.search(r"\bt=(\d+)", headers.get("RateLimit", ""))
        retry_after = headers.get("Retry-After", "")
        limits = [0]
        if retry_after.isdecimal():
            limits.append(int(retry_after))
        if restart is not None:
            limits.append(int(restart[1]))
        delay = (max(limits) if len(limits) > 1 else 300) + 1
        print(f"Hugging Face rate limited checkpoint staging. Retrying in {delay}s.", file=sys.stderr, flush=True)
        time.sleep(delay)
PYTHON
elif [[ "$weights_uri" == s3://* && " $* " == *" --nvlink-rack "* ]]; then
    PYTHONPATH="$PWD/vendor/skyrl" uv run --no-sync python "$cohort_dir/stage_snowball.py" "$weights_uri" "$stage/weights"
else
    uv run --no-sync fsutil cp -r "$weights_uri" "$stage/weights"
fi
export HF_HOME="$stage/bundle/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0
export PYTHONPATH="$PWD"
launcher=("$UV_PROJECT_ENVIRONMENT/bin/python")
for argument in "$@"; do
    if [[ "$argument" == --nvlink-rack ]]; then
        export PYTHONPATH="$PWD/vendor/skyrl:$PWD/lib/skyrlrecipe/src:$PWD/lib/shellbox/src:$PWD"
        # Match vendor/skyrl/uv.lock for the NVML placement check.
        launcher=(uv run --no-sync --with nvidia-ml-py==13.610.43 --with omegaconf==2.3.1 python)
    fi
done
exec "${launcher[@]}" "$cohort_dir/run_h100_cohort.py" \
    --weights "$stage/weights" --bundle "$stage/bundle" --output "$IRIS_OUTPUT_DIR/agentx-makespan" \
    --copies "$copies" --concurrency "$concurrency" "${@:5}"
