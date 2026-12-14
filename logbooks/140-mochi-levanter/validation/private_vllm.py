# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Install the locked GB200 wheel into an empty task directory before serving."""

import hashlib
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path

VERSION = "0.0.0.dev20261124+marin.36cef9c0caf3.cu132"
WHEEL_HASH = "sha256:cb6d912d4f84ebf0e085b121041ac321d445cc052a8d20f538dfbee86c3a29c7"
WHEEL_URL = (
    "https://github.com/marin-community/vllm/releases/download/marin-vllm-gpu-20261124-36cef9c0caf3/"
    f"vllm-{VERSION}-cp38-abi3-manylinux_2_28_aarch64.whl"
)
SPEC_DECODE = "v1/worker/gpu/spec_decode"
PINS = {
    "model_executor/models/grugmoe.py": "b3c4562e628a55e8721b7f9ab9727bc4686c2d66f3f4e8b2ae016b04803b1b2f",
    "v1/worker/gpu/spec_decode/rejection_sampler.py": "030db5bfca162cc1f305112f299de5d6d61c59d3ed0807fee46575441ca4086d",
    f"{SPEC_DECODE}/rejection_sampler_utils.py": "214b61fa0abe88573beb779872c035b3954e5651a85bd438d99ee5905d3a62ec",
    "v1/worker/gpu/spec_decode/dspark/speculator.py": "dcf4abdedbd2bddd0d76be198ccf5b4e467c46f645038c35fcab821491a35b03",
    "v1/worker/gpu/sample/gumbel.py": "3ec1df510bdad13e8b0a457b5b67c98affdf6e57369e56cb471246cc8f40dd34",
    "v1/worker/gpu/sample/states.py": "4e3671f93695ba5a48fad7d2d13beb231ac8741034904ed5a15d9f7b9b86662e",
    "v1/worker/gpu/sample/sampler.py": "832c9945d201a1e730ff9b4b52076aa83bd4a5064e1e4cfea952cf84d4a8d1f0",
    "v1/worker/gpu/input_batch.py": "d5dd956eb319bd69dd9e762047833d81ad40b21fce619fcb2133759e73620694",
    "v1/core/sched/async_scheduler.py": "e586a0ef3c6778be56a93e7f9bb712d4de9de6e7d7fe7e3e1d51dae83ecfc508",
    "v1/core/sched/scheduler.py": "1ed0da5612570e5f7521309694a7d48056b48c674ab288ceaf2e7aad45a130ef",
    "v1/worker/gpu/sample/prompt_logprob.py": "4cf22d390e7bf59e44c458cff7180268db63e95d06af2f1e14d720a2d77c9663",
    "v1/worker/gpu/model_states/mamba_hybrid.py": "573e130ac5587d4822fabf97adad1ad0fda02ff83c5e70df879a5bb175ae845c",
    "model_executor/layers/mamba/ops/causal_conv1d.py": (
        "044d005cfe59fd0818ed421274e04f3e8dd679b8cdb64fca9f4422f2643484b2"
    ),
    "entrypoints/openai/completion/serving.py": "75d05ddddf303734a078a3e42fcb173fef58ea56da09bc0b5c7525cb9bbbf527",
}


def requirement(lock):
    with lock.open("rb") as handle:
        packages = tomllib.load(handle)["package"]
    (wheel,) = [
        w
        for package in packages
        if package["name"] == "vllm" and package["version"] == VERSION
        for w in package["wheels"]
        if w["url"].endswith("manylinux_2_28_aarch64.whl")
    ]
    if wheel["hash"] != WHEEL_HASH or wheel["url"] != WHEEL_URL:
        raise ValueError("Unexpected vLLM lock entry")
    return f"vllm @ {wheel['url']} --hash={WHEEL_HASH}\n"


def install(target, spec):
    if target.is_symlink() or any(target.iterdir()):
        raise ValueError("Expected an empty task-local directory")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--no-config",
            "--no-cache",
            "--no-index",
            "--no-deps",
            "--require-hashes",
            "--python",
            sys.executable,
            "--target",
            str(target),
            "--link-mode",
            "copy",
            "-r",
            "-",
        ],
        input=spec,
        text=True,
        check=True,
        timeout=180,
    )


def inspect_install(stage, target):
    # Inspect without importing any code from the old vLLM installation.
    dist = importlib.metadata.distribution("vllm")
    package = dist.locate_file("vllm")
    spec = importlib.util.find_spec("vllm")
    hashes = {}
    for name in PINS:
        path = package / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    local = target.resolve() / "vllm"
    isolated = (
        spec is not None
        and spec.origin is not None
        and Path(spec.origin).resolve() == local / "__init__.py"
        and all((package / name).resolve() == local / name for name in PINS)
        and (target / "bin/vllm").is_file()
        and (target / "bin/vllm").resolve() == local.parent / "bin/vllm"
    )
    record = dict(stage=stage, version=dist.version, hashes=hashes, private=isolated)
    print("VLLM_AUDIT", json.dumps(record), flush=True)
    if stage == "after":
        if not isolated or dist.version != VERSION or hashes != PINS:
            raise RuntimeError("Private vLLM import path, version or file hashes did not match")
        print("VLLM_PIN", dist.version, WHEEL_HASH, flush=True)


if __name__ == "__main__":
    phase, directory = sys.argv[1:]
    destination = Path(directory)
    if phase not in ("before", "after"):
        raise ValueError("Unknown phase")
    inspect_install(phase, destination)
    if phase == "before":
        install(destination, requirement(Path("vendor/skyrl/uv.lock")))
