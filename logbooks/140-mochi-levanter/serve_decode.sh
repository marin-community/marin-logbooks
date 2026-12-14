#!/bin/bash
set -euo pipefail
source vendor/skyrl/cloud/iris/load_runtime_environment.sh
load_runtime_environment "$PWD/.decode-env/runtime"
export VIRTUAL_ENV="$PWD/.decode-env"
export RUNAI_STREAMER_NO_BOTO3_SESSION=0 RUNAI_STREAMER_S3_REQUEST_TIMEOUT_MS=10000 RUNAI_STREAMER_LOG_TO_STDERR=1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_NCCL_SYMM_MEM=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
if [[ "$1" == 2 ]]; then
  export PYTHONPATH="$(dirname "$0")/tp2_overlay:${PYTHONPATH:-}"
fi
shift
python - <<'PY'
import hashlib
import importlib.metadata
v=importlib.metadata.distribution("vllm")
assert "36cef9c0caf3" in v.version, v.version
p=v.locate_file("vllm/model_executor/models/grugmoe.py")
assert hashlib.sha256(p.read_bytes()).hexdigest()=="b3c4562e628a55e8721b7f9ab9727bc4686c2d66f3f4e8b2ae016b04803b1b2f"
print("VLLM_PIN",v.version,flush=True)
PY
exec vllm serve "$@"
