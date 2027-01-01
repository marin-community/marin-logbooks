# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Freeze one saved CSV per mask after the corresponding p1 job has stopped."""

import csv
import io
import sys
from pathlib import Path

import fsspec
from masks import VERSION, matrix, requests
from rigging.filesystem.s3_compat import configure_coreweave_s3

OUT = f"s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2/{VERSION}/main"
HEADER = b"model,method,hint,problem_id,passed\r\n"


def select(folder, label, expected):
    """Use the longest intact attempt. Break ties by first capture without consulting correctness."""
    files = sorted(folder.glob("*"), key=lambda path: path.stat().st_birthtime)
    candidates = [HEADER]
    for path in files:
        raw = path.read_bytes()
        if not raw.endswith(b"\n"):
            raw = raw[: raw.rfind(b"\n") + 1]
        if not raw:
            continue
        seen = set()
        for row in csv.DictReader(io.StringIO(raw.decode())):
            key = (int(row["problem_id"]), float(row["hint"]))
            assert key in expected and key not in seen and row["model"] == label and row["method"] == "masking"
            assert len(row["passed"]) == 2 and set(row["passed"]) <= set("01E")
            seen.add(key)
        assert raw.count(b"\n") == len(seen) + 1
        candidates.append(raw)
    return max(candidates, key=lambda data: data.count(b"\n"))


def freeze(root, shards, publish):
    source = matrix((root / "requests.json.gz").read_bytes())
    if publish:
        configure_coreweave_s3()
    for rep in range(8):
        expected = {(int(r["problem_id"]), float(r["hint"])) for r in requests(source, rep, "main")}
        for shard in shards:
            width, index = shard.split("s")
            if int(index) != rep % 2:
                continue
            label = f"mochiko_sft_d{int(width)}"
            stem = f"{label}.m{rep}"
            raw = select(root / "masks/snapshots/main" / f"{stem}.p1.csv", label, expected)
            print(stem, raw.count(b"\n") - 1, flush=True)
            if publish:
                fs, path = fsspec.core.url_to_fs(f"{OUT}/{stem}.base.csv")
                if not fs.exists(path):
                    fs.pipe_file(path, raw)
                assert fs.cat_file(path) == raw


if __name__ == "__main__":
    freeze(Path(sys.argv[1]), sys.argv[3:], sys.argv[2] == "publish")
