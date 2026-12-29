# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read one Mochi shard through vLLM's weight streamer, with and without Marin's vLLM environment defaults."""

import json
import os
import subprocess

from marin.inference.vllm_server import IsolatedCudaVllm, VllmType, _vllm_env
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.post_training.mochi_assets import MOCHI_STEP_400407_EXPORT
from experiments.reap.server import result

READ_SHARD = """
import sys
from runai_model_streamer import SafetensorsStreamer
with SafetensorsStreamer() as streamer:
    streamer.stream_files([sys.argv[1]])
    tensors = [tuple(tensor.shape) for _, tensor in streamer.get_tensors()]
print("STREAMED", len(tensors), "tensors")
"""


def main() -> None:
    configure_coreweave_s3()
    with StoragePath(prefix_join(MOCHI_STEP_400407_EXPORT, "model.safetensors.index.json")).open("rb") as stream:
        shard = min(json.load(stream)["weight_map"].values())
    launcher = IsolatedCudaVllm(source=VllmType.MARIN_FORK)
    arguments = launcher._install().executable_args
    command = [*launcher.command()[: -len(arguments)], "-c", READ_SHARD, prefix_join(MOCHI_STEP_400407_EXPORT, shard)]
    streamed = {}
    for name, base in {"plain": dict(os.environ), "marin defaults": _vllm_env()}.items():
        run = subprocess.run(command, env={**base, **launcher.env()}, capture_output=True, text=True, timeout=900)
        streamed[name] = run.returncode == 0 and "STREAMED" in run.stdout
        last = (run.stdout if streamed[name] else run.stderr).strip().splitlines()[-1:]
        result(name, "streamed" if streamed[name] else "FAILED", last)
    result("STREAM SMOKE DONE")
    if not streamed["marin defaults"]:
        raise RuntimeError("Marin's defaults do not let the streamer read S3")


if __name__ == "__main__":
    main()
