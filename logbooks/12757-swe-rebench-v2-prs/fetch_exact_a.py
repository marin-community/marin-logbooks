# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fetch the conversion inputs for frozen PRs directly from their pinned Parquet locations."""

import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from inventory import OUT, SUPPLEMENT

PANEL = OUT / "exact-a-pilot"
COLUMNS = [
    "base_commit", "instance_id", "repo", "problem_statement", "patch", "test_patch",
    "install_config", "FAIL_TO_PASS", "PASS_TO_PASS", "meta.llm_metadata.code",
]


def check_row(row, item):
    return (
        all(row[key] == item[key] for key in ("instance_id", "repo", "base_commit"))
        and row["meta"]["llm_metadata"]["code"] == "A"
        and all(row["install_config"][key] == item[key] for key in ("base_image_name", "log_parser"))
    )


def fetch(folder: Path = PANEL):
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["revision"] == SUPPLEMENT
    dest = folder / "rows"
    dest.mkdir(exist_ok=True)
    shards = {}
    for item in manifest["sample"]:
        path = dest / (item["instance_id"] + ".json")
        if path.exists():
            assert check_row(json.loads(path.read_text()), item)
        else:
            shards.setdefault(item["shard"], {})[item["row"]] = item
    fs = HfFileSystem()
    for shard, pending in shards.items():
        url = f"datasets/{manifest['dataset']}@{SUPPLEMENT}/{shard}"
        with fs.open(url, "rb", block_size=65536) as stream:
            reader = pq.ParquetFile(stream, pre_buffer=False)
            start = 0
            for group in range(reader.num_row_groups):
                end = start + reader.metadata.row_group(group).num_rows
                wanted = {i: pending[i] for i in pending if start <= i < end}
                if wanted:
                    pos = start
                    for batch in reader.iter_batches(row_groups=[group], columns=COLUMNS, batch_size=8, use_threads=False):
                        for i in list(wanted):
                            if pos <= i < pos + batch.num_rows:
                                item = wanted.pop(i)
                                row = batch.slice(i - pos, 1).to_pylist()[0]
                                assert check_row(row, item)
                                path = dest / (item["instance_id"] + ".json")
                                tmp = path.with_suffix(".tmp")
                                tmp.write_text(json.dumps(row, ensure_ascii=False, sort_keys=True))
                                tmp.replace(path)
                        if not wanted:
                            break
                        pos += batch.num_rows
                start = end
        print(f"Fetched {shard}. Total staged {len(list(dest.glob('*.json')))}", flush=True)
    assert all((dest / (i["instance_id"] + ".json")).exists() for i in manifest["sample"])


if __name__ == "__main__":
    fetch()
