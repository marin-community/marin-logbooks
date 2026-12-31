# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage candidate statements and provenance for the SimpleQA topic capacity check."""

import argparse
import json
from collections import Counter
from pathlib import PurePosixPath

import pyarrow as pa
from huggingface_hub import HfFileSystem
from iris.cluster.client.job_info import get_job_info
from p1_factual_sources import UNIQUE_RELATIONS
from pyarrow import compute as pc
from pyarrow import parquet as pq
from rigging.filesystem.storage_path import StoragePath

TOPIC_PROPERTIES = {
    "politics": ("P194", "P1001", "P1313", "P1906"),
    "science-technology": ("P61", "P65", "P287", "P575"),
    "art": ("P170", "P186", "P195"),
    "sports": ("P115", "P641", "P1346"),
    "geography": ("P36", "P2044", "P206", "P706"),
    "music": ("P86", "P175", "P676"),
    "history": ("P571", "P576", "P2348"),
    "other": ("P50", "P123", "P407"),
    "biography": ("P19", "P569", "P570"),
}
CLAIMS = "permutans/wikidata-claims"
COLUMNS = (
    "id",
    "property",
    "statement_id",
    "rank",
    "snaktype",
    "datatype",
    "datavalue",
    "qualifiers",
    "references",
)


def stage_shard(fs: HfFileSystem, source: str, target: StoragePath, properties: pa.Array) -> dict:
    counts = Counter()
    with fs.open(source, "rb", block_size=8 * 1024**2, cache_type="readahead") as handle:
        parquet = pq.ParquetFile(handle)
        schema = pa.schema([parquet.schema_arrow.field(name) for name in COLUMNS])
        with target.open("wb") as stream, pq.ParquetWriter(stream, schema, compression="zstd") as writer:
            for batch in parquet.iter_batches(batch_size=65536, columns=list(COLUMNS)):
                batch = batch.select(COLUMNS)
                prop = batch.column(schema.get_field_index("property"))
                key = batch.column(schema.get_field_index("id"))
                scoped = batch.filter(pc.and_(pc.is_in(prop, value_set=properties), pc.starts_with(key, pattern="Q")))
                if not scoped.num_rows:
                    continue
                writer.write_batch(scoped)
                for row in pc.value_counts(scoped.column(schema.get_field_index("property"))).to_pylist():
                    counts[row["values"]] += row["counts"]
        return {"physical_rows": parquet.metadata.num_rows, "candidate_statements": dict(counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--world-only", action="store_true", help="Stage only scoped single-valued fact relations")
    args = parser.parse_args()
    job = get_job_info()
    if job is None:
        raise ValueError("The regional seed staging must run as an Iris job")
    (source,) = [
        row for row in json.loads((args.output / "source-inventory.json").read_text()) if row["source"] == CLAIMS
    ]
    if source["license"] != "cc0-1.0":
        raise ValueError("The candidate claims release must carry a CC0 license")
    fs = HfFileSystem()
    selected = (
        list(UNIQUE_RELATIONS) if args.world_only else [prop for group in TOPIC_PROPERTIES.values() for prop in group]
    )
    properties = pa.array(selected, type=pa.large_string())
    files = sorted(source["scoped_files"])
    if args.smoke:
        files = files[len(files) // 2 : len(files) // 2 + 1]
    for shard in files[job.task_index :: job.num_tasks]:
        name = PurePosixPath(shard).stem
        target = args.output / "scoped-claims" / f"{name}.parquet"
        receipt = target.parent / f"{name}.json"
        if receipt.exists():
            continue
        uri = f"datasets/{CLAIMS}@{source['revision']}/{shard}"
        counts = stage_shard(fs, uri, target, properties)
        receipt.write_text(json.dumps({"source": uri, "output": str(target), "properties": selected, **counts}))
        print("P1_SIMPLEQA_CLAIMS", name, counts["physical_rows"], counts["candidate_statements"], flush=True)


if __name__ == "__main__":
    main()
