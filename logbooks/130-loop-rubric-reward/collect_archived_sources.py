# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reassemble hash-checked task source and inventory chunks from regional Iris logs."""

import argparse
import base64
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources: dict[str, dict[int, bytes]] = defaultdict(dict)
    totals: dict[str, int] = {}
    inventory: dict[int, bytes] = {}
    inventory_total = None
    for line in args.log.read_text().splitlines():
        if " | {" not in line:
            continue
        record = json.loads(line.split(" | ", 1)[1])
        chunk = base64.b64decode(record["base64"])
        if record["kind"] == "source":
            sources[record["sha256"]][record["chunk"]] = chunk
            totals[record["sha256"]] = record["chunks"]
        else:
            assert record["kind"] == "inventory"
            inventory[record["chunk"]] = chunk
            inventory_total = record["chunks"]
    assert inventory_total and set(inventory) == set(range(inventory_total))
    index = json.loads(b"".join(inventory[number] for number in range(inventory_total)))
    assert index["validation"] == "passed" and index["unique_sources"] == len(sources)
    target = args.output / "bundle-sources"
    target.mkdir(parents=True, exist_ok=True)
    for digest, chunks in sources.items():
        assert set(chunks) == set(range(totals[digest]))
        content = b"".join(chunks[number] for number in range(totals[digest]))
        assert hashlib.sha256(content).hexdigest() == digest
        (target / (digest + ".py.b64")).write_bytes(base64.encodebytes(content))
    for bundle in index["bundles"]:
        for file in bundle["files"]:
            file["local_source"] = "bundle-sources/" + file["sha256"] + ".py.b64"
            assert (args.output / file["local_source"]).exists()
    (args.output / "bundle-source-index.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    main()
