# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze whole desk operation families before sampling any policy rollouts."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq

from experiments.post_training.festival.browser import ATOMIC_DIGEST, desk_catalog


def split(root: Path, output: Path):
    archive = root / "desk-fresh-atomic-v1.parquet"
    tasks = desk_catalog(archive, ATOMIC_DIGEST)
    rows = {r["i"]: r for r in map(json.loads, (root / "glm-requests.jsonl").read_text().splitlines())}
    operations = {}
    for index, variant in json.loads((root / "business-picks.json").read_text()):
        row = rows[index]
        text = row["requests"][variant]
        key = "desk-fresh." + sha256(text.encode()).hexdigest()[:16]
        assert tasks[key].context.events[0].model_dump()["content"] == text
        operations[key] = row["op"]
    assert set(operations) == set(tasks) and list(Counter(operations.values()).values()) == [2] * 30
    ranked = sorted(set(operations.values()), key=lambda op: sha256(f"desk-206:{op}".encode()).digest())
    held = set(ranked[:10])
    table = pq.read_table(archive)
    output.mkdir(exist_ok=True)
    for name, families in (("train", set(ranked) - held), ("held", held)):
        path = output / f"{name}.parquet"
        mask = [operations[key] in families for key in tasks]
        with path.open("xb") as stream:
            pq.write_table(table.filter(mask), stream, compression="zstd")
        assert pq.read_table(path).equals(table.filter(mask))
        print(name, sum(mask), len(families), sha256(path.read_bytes()).hexdigest())
    (output / "operations.json").write_text(json.dumps(operations, sort_keys=True))


if __name__ == "__main__":
    split(Path(sys.argv[1]), Path(sys.argv[2]))
