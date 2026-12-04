# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

d = Path("artifacts/issue-12757/atlas-sample")
m = json.loads((d / "manifest.json").read_bytes())
fs = HfFileSystem()
for shard in sorted(set(r["shard"] for r in m["sample"])):
    with fs.open(f"datasets/{m['dataset']}@{m['revision']}/{shard}", "rb", block_size=65536, cache_type="none") as f:
        rd = pq.ParquetFile(f, pre_buffer=False)
        md = rd.metadata
        needed = [
            r["row"]
            for r in m["sample"]
            if r["shard"] == shard and not (d / "rows" / (r["instance_id"] + ".json")).exists()
        ]
        offset = 0
        cap = {}
        for g in range(md.num_row_groups):
            group = md.row_group(g)
            if any(offset <= k < offset + group.num_rows for k in needed):
                for ix in range(group.num_columns):
                    col = group.column(ix)
                    cap[col.path_in_schema] = max(cap.get(col.path_in_schema, 0), col.total_uncompressed_size)
            offset += group.num_rows
        print(
            shard,
            len(needed),
            [
                (k, round(v / (1024**2), 1))
                for k, v in cap.items()
                if k.split(".")[0]
                in ("patch", "test_patch", "install_config", "FAIL_TO_PASS", "PASS_TO_PASS", "problem_statement")
            ],
            flush=True,
        )
