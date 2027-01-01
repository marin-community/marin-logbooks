# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run one half of one checkpoint's masking evaluation on an unpinned Iris worker."""

import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import fsspec
from marin.inference.backend import ModelSpec
from marin.inference.config import VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.vllm_backend import VllmBackend
from rigging.filesystem.s3_compat import configure_coreweave_s3
from scratch_olymp.d2048 import COMPILATION, MATRIX, ROOT
from scratch_olymp.masks import STEPS, VERSION, matrix, requests


def score(server, directory, label, arm, rep, tag, rows, previous):
    out = f"{MATRIX}/{VERSION}/{arm}"
    if tag != "p1":
        assert arm == "main" and not previous
        fs, folder = fsspec.core.url_to_fs(out)
        fs.invalidate_cache()
        prefix = f"{label}.m{rep}."
        previous = [Path(key).name[len(prefix) : -4] for key in fs.glob(f"{folder}/{prefix}*.csv")]
        previous.remove("base")
        previous = ["base", *sorted(set(previous) - {"p1"})]
        tag = f"{tag}t{uuid4().hex}"
    uri = f"{out}/{label}.m{rep}.{tag}.csv"
    batch = requests(rows, rep, arm)
    expected = {(int(r["problem_id"]), float(r["hint"])) for r in batch}
    done = set()
    excluded = []
    for old in previous:
        path = f"{out}/{label}.m{rep}.{old}.csv"
        with fsspec.open(path, "rt") as handle:
            for row in csv.DictReader(handle):
                key = (int(row["problem_id"]), float(row["hint"]))
                assert key in expected and key not in done and row["model"] == label
                assert len(row["passed"]) == (16 if rep == 8 else 2) and set(row["passed"]) <= set("01E")
                done.add(key)
        excluded.append(path)
    if len(done) == len(batch):
        return
    print(f"Starting {uri} with {len(batch)} prompts, {len(done)} already scored", flush=True)
    path = Path(directory) / "requests.json.gz"
    path.write_bytes(gzip.compress(json.dumps(batch).encode(), compresslevel=1))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scratch_olymp.sample",
            "--label",
            label,
            "--urls",
            server.base_url,
            "--requests",
            str(path),
            "--out",
            out,
            "--tag",
            f".m{rep}.{tag}",
            "--concurrency",
            "192",
            "--graders",
            "8",
            "--exclude",
            *excluded,
        ],
        check=True,
    )
    with fsspec.open(uri, "rt") as handle:
        records = list(csv.DictReader(handle))
    keys = {(int(r["problem_id"]), float(r["hint"])) for r in records}
    assert len(records) == len(keys) and not keys & done and keys | done == expected
    assert all(len(r["passed"]) == (16 if rep == 8 else 2) and set(r["passed"]) <= set("01E") for r in records)
    print(f"Verified {uri} ({len(records)} rows)", flush=True)


def backend(width: int, label: str) -> tuple[VllmBackend, ModelSpec]:
    spec = ModelSpec(
        weights=f"{ROOT}/exports/grug/mochiko/d{width}-sft-step{STEPS[width]}/hf-bf16/",
        tokenizer=str(Path("scratch_olymp/tokenizer").resolve()),
        api_model=label,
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
    return VllmBackend(engine), spec


def main(width: int, arm: str, shard: int, tag: str, previous: list[str]):
    assert shard in (0, 1) and arm in ("main", "redact")
    configure_coreweave_s3()
    with fsspec.open(f"{MATRIX}/inputs/requests_paper_protocol.json.gz", "rb") as handle:
        rows = matrix(handle.read())
    label = f"mochiko_sft_d{width}"
    worker, spec = backend(width, label)
    with TemporaryDirectory() as directory, worker.serve(spec) as server:
        for rep in range(shard, 8 + (arm == "redact"), 2):
            score(server, directory, label, arm, rep, tag, rows, previous)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5:])
