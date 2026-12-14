#!/bin/bash
set -euo pipefail
source vendor/skyrl/cloud/iris/load_runtime_environment.sh
load_runtime_environment "$PWD/.decode-env/runtime"
export VIRTUAL_ENV="$PWD/.decode-env"
export RUNAI_STREAMER_NO_BOTO3_SESSION=0 RUNAI_STREAMER_S3_REQUEST_TIMEOUT_MS=10000 RUNAI_STREAMER_LOG_TO_STDERR=1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_NCCL_SYMM_MEM=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
[[ "$1" == 1 ]]
shift
python - <<'PY'
import hashlib
import importlib.metadata
v=importlib.metadata.distribution("vllm")
assert "36cef9c0caf3" in v.version, v.version
p=v.locate_file("vllm/model_executor/models/grugmoe.py")
assert hashlib.sha256(p.read_bytes()).hexdigest()=="b3c4562e628a55e8721b7f9ab9727bc4686c2d66f3f4e8b2ae016b04803b1b2f"
pins = {
    "spec_decode/rejection_sampler": "030db5bfca162cc1f305112f299de5d6d61c59d3ed0807fee46575441ca4086d",
    "spec_decode/rejection_sampler_utils": "214b61fa0abe88573beb779872c035b3954e5651a85bd438d99ee5905d3a62ec",
    "spec_decode/dspark/speculator": "dcf4abdedbd2bddd0d76be198ccf5b4e467c46f645038c35fcab821491a35b03",
    "sample/gumbel": "3ec1df510bdad13e8b0a457b5b67c98affdf6e57369e56cb471246cc8f40dd34",
    "sample/states": "4e3671f93695ba5a48fad7d2d13beb231ac8741034904ed5a15d9f7b9b86662e",
    "sample/sampler": "832c9945d201a1e730ff9b4b52076aa83bd4a5064e1e4cfea952cf84d4a8d1f0",
    "input_batch": "d5dd956eb319bd69dd9e762047833d81ad40b21fce619fcb2133759e73620694",
}
for name, expected in pins.items():
    source = v.locate_file(f"vllm/v1/worker/gpu/{name}.py")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, name
print("VLLM_PIN",v.version,flush=True)
PY
exec vllm serve "$@"
