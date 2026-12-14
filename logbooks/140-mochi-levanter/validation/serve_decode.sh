#!/bin/bash
set -euo pipefail
# stdout is the worker's private pipe. Keep trusted bootstrap diagnostics on stderr.
exec 3>&1 1>&2
trap 'echo "DECODE_PREFLIGHT_FAILED line=$LINENO status=$?" >&2' ERR
source vendor/skyrl/cloud/iris/load_runtime_environment.sh
load_runtime_environment "$PWD/.decode-env/runtime"
export VIRTUAL_ENV="$PWD/.decode-env"
export RUNAI_STREAMER_NO_BOTO3_SESSION=0 RUNAI_STREAMER_S3_REQUEST_TIMEOUT_MS=10000 RUNAI_STREAMER_LOG_TO_STDERR=1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_NCCL_SYMM_MEM=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
python="$VIRTUAL_ENV/bin/python"
audit="$(dirname "$0")/private_vllm.py"
target="${MOCHI_PRIVATE_VLLM:?}"
# The two arms run sequentially in one task. Install once, recheck the
# package origin, executable and all fourteen source pins for each launch.
case "$1" in
  tp1ds4) "$python" -I -B "$audit" before "$target" ;;
  tp1) ;;
  *) exit 2 ;;
esac
shift
export PYTHONPATH="$target:$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$python" -P -B "$audit" after "$target"
trap - ERR
# Route both streams into the allowlist before the server can see any requests.
exec 1>&3 2>&1 3>&-
exec "$python" -P -B "$target/bin/vllm" serve "$@"
