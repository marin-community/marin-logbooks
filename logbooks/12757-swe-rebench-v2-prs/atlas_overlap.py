# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join supplement PRs to the 7,207 retained V2.1 release rows using only identity columns."""

import argparse
import json

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from inventory import HERE, SUPPLEMENT, batches
from rigging.filesystem.buckets import filesystem_for
from taskcompendium.identity import canonical_sha256

V21 = "26c0145ded93168b0d5d095420155901ad2d5a2f"


def main(release):
    fs, prefix = filesystem_for(release)
    census = json.loads(fs.cat(prefix + "/result.json"))["population"]
    retained = set()
    for path in fs.glob(prefix + "/population/outputs/main/*.parquet"):
        with fs.open(path, "rb", block_size=8192) as stream:
            for batch in pq.ParquetFile(stream).iter_batches(columns=["id"], use_threads=False):
                retained.update(batch.column(0).to_pylist())
    assert len(retained) == census["task_count"] == 7207
    hf = HfFileSystem()
    upstream = {}
    for i in range(6):
        shard = f"data/train-{i:05}-of-00006.parquet"
        path = f"datasets/ibragim-bad/SWE-rebench-V2.1@{V21}/{shard}"
        with hf.open(path, "rb", block_size=8192) as stream:
            offset = 0
            for batch in pq.ParquetFile(stream).iter_batches(columns=["instance_id"], use_threads=False):
                for name in batch.column(0).to_pylist():
                    source = dict(
                        dataset="ibragim-bad/SWE-rebench-V2.1",
                        revision=V21,
                        row=f"{shard}:{offset}",
                        importer_revision=census["source_version"],
                    )
                    key = "swe-rebench-v2-1-repaired-" + canonical_sha256(source)
                    if key in retained:
                        upstream[key] = name.casefold()
                    offset += 1
    assert set(upstream) == retained
    identities = set(upstream.values())
    overlap = set()
    for _, _, batch in batches(hf, "SWE-rebench-V2-PRs", SUPPLEMENT, 3, ["instance_id"]):
        overlap.update(n.casefold() for n in batch.column(0).to_pylist() if n.casefold() in identities)
    sample = {r["instance_id"].casefold() for r in json.loads((HERE / "pilot.json").read_text())["sample"]}
    result = dict(
        release=release.rstrip("/").rsplit("/", 1)[-1],
        hf_revision=V21,
        population=len(retained),
        distinct_prs=len(identities),
        supplement_overlap=sorted(overlap),
        pilot_overlap=sorted(sample & identities),
    )
    (HERE / "atlas-overlap.json").write_text(json.dumps(result, indent=2) + "\n")
    print(len(overlap), "supplement PRs match retained V2.1", len(sample & identities), "pilot matches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", help="Authorized retained-census directory")
    main(parser.parse_args().release)
