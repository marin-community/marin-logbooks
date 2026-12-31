# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one quarter of the #67 matrix against a worker-local d2048 SFT server."""

import gzip
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import fsspec
from marin.inference.backend import ModelSpec
from marin.inference.config import VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.vllm_backend import VllmBackend
from rigging.filesystem.s3_compat import configure_coreweave_s3

ROOT = "s3://marin-us-east-02a/marin"
MATRIX = f"{ROOT}/experiments/hinted-scaling-laws/olympiadbench-v2"
LABEL = "mochiko_sft_d2048"
SHARDS = 4
COMPILATION = {
    "cudagraph_mode": "PIECEWISE",
    "splitting_ops": [
        "vllm::unified_attention_with_output",
        "vllm::unified_kv_cache_update",
        "vllm::grug_moe_short_conv",
    ],
}


def main(shard: int, tag: str, exclude: list[str]) -> None:
    assert 0 <= shard < SHARDS
    configure_coreweave_s3()
    with fsspec.open(f"{MATRIX}/inputs/requests_paper_protocol.json.gz", "rb") as handle:
        requests = json.loads(gzip.decompress(handle.read()))
    assert len(requests) == 13818
    spec = ModelSpec(
        weights=f"{ROOT}/exports/grug/mochiko/d2048-sft-step302416/hf-bf16/",
        tokenizer=str(Path("scratch_olymp/tokenizer").resolve()),
        api_model=LABEL,
        num_chips=1,
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=8192,
        chat_template_content=None,
    )
    engine = VllmEngineConfig(
        launcher=VllmLauncherType.CUDA,
        source=VllmSource.MARIN_FORK,
        max_num_batched_tokens=16384,
        max_num_seqs=1024,
        extra_args=("--compilation-config=" + json.dumps(COMPILATION, separators=(",", ":")),),
    )
    with TemporaryDirectory() as directory, VllmBackend(engine).serve(spec) as server:
        path = Path(directory) / "requests.json.gz"
        path.write_bytes(gzip.compress(json.dumps(requests[shard::SHARDS]).encode()))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scratch_olymp.sample",
                "--label",
                LABEL,
                "--urls",
                server.base_url,
                "--requests",
                str(path),
                "--out",
                f"{MATRIX}/mochiko-sft",
                "--tag",
                f".p{tag}.shard{shard}",
                "--concurrency",
                "64",
                "--exclude",
                *exclude,
            ],
            check=True,
        )


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3:])
