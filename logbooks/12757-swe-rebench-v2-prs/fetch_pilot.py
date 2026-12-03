# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fetch complete frozen pilot rows from the revision-checked dataset viewer."""

import json

import requests
from inventory import HERE, OUT, SUPPLEMENT


def fetch():
    manifest = json.loads((HERE / "pilot.json").read_text())
    folder = OUT / "rows"
    folder.mkdir(exist_ok=True)
    with requests.Session() as session:
        for item in manifest["sample"]:
            # The viewer uses split-level offsets. This pilot lies entirely in the first shard.
            if item["shard"] != "data/train-00000-of-00003.parquet":
                raise ValueError("Need a shard-to-split offset for this locator")
            params = dict(dataset=manifest["dataset"], config="default", split="train", offset=item["row"], length=1)
            response = session.get("https://datasets-server.huggingface.co/rows", params=params, timeout=45)
            response.raise_for_status()
            if response.headers.get("x-revision") != SUPPLEMENT:
                raise ValueError("Dataset viewer revision differs from frozen source")
            (entry,) = response.json()["rows"]
            row = entry["row"]
            if (
                entry["truncated_cells"]
                or entry["row_idx"] != item["row"]
                or (row["instance_id"], row["base_commit"]) != (item["instance_id"], item["base_commit"])
            ):
                raise ValueError(f"Incomplete or mismatched row for {item['instance_id']}")
            (folder / f"{row['instance_id']}.json").write_text(json.dumps(row, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    fetch()
