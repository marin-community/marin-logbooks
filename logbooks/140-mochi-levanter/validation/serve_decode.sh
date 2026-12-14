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
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
[[ "$1" == 1 ]]
shift
"$VIRTUAL_ENV/bin/python" -I - <<'PY'
import hashlib
import importlib.metadata

v = importlib.metadata.distribution("vllm")
if "36cef9c0caf3" not in v.version:
    raise RuntimeError(f"Unexpected vLLM version {v.version}")


def check(path, expected):
    actual = hashlib.sha256(v.locate_file("vllm/" + path).read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Unexpected source for {path}, SHA-256 {actual}")


check("model_executor/models/grugmoe.py", "b3c4562e628a55e8721b7f9ab9727bc4686c2d66f3f4e8b2ae016b04803b1b2f")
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
    check(f"v1/worker/gpu/{name}.py", expected)
extra_pins = {
    "v1/core/sched/async_scheduler.py": "e586a0ef3c6778be56a93e7f9bb712d4de9de6e7d7fe7e3e1d51dae83ecfc508",
    "v1/core/sched/scheduler.py": "1ed0da5612570e5f7521309694a7d48056b48c674ab288ceaf2e7aad45a130ef",
    "v1/worker/gpu/sample/prompt_logprob.py": "4cf22d390e7bf59e44c458cff7180268db63e95d06af2f1e14d720a2d77c9663",
    "v1/worker/gpu/model_states/mamba_hybrid.py": "573e130ac5587d4822fabf97adad1ad0fda02ff83c5e70df879a5bb175ae845c",
    "model_executor/layers/mamba/ops/causal_conv1d.py": "044d005cfe59fd0818ed421274e04f3e8dd679b8cdb64fca9f4422f2643484b2",
    "entrypoints/openai/completion/serving.py": "75d05ddddf303734a078a3e42fcb173fef58ea56da09bc0b5c7525cb9bbbf527"
}
for name, expected in extra_pins.items():
    check(name, expected)
print("VLLM_PIN", v.version, flush=True)
PY
trap - ERR
# Route both streams into the allowlist before the server can see any requests.
exec 1>&3 2>&1 3>&-
exec "$VIRTUAL_ENV/bin/vllm" serve "$@"
