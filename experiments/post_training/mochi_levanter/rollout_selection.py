# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the five single-turn families. Use the six-family v2 holdout lock directly for mixed runs."""

import argparse
import json
import os
from collections import Counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from finestore.rl.strata import SELECTION_MANIFEST_FILENAME, SELECTION_SUMMARY_FILENAME, read_selection_manifest
from marin.execution.lazy import ArtifactStep
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.mochi_rl import _BIG_MOCHI
from experiments.post_training.rl_compose import selection_artifact, selection_summary
from experiments.post_training.task_sets import content_sha256

# Hash the sorted, filtered parent manifest independently of the new files.
SINGLE = (
    "datasets/mochi-rl/big-mochi-single-no-goedel",
    "2026.12.14.91404",
    "8c514dfc3a38ae9954a7efe032b51fb67f5ee97bc1b9812d8f93f6ca81ad3013",
)
# Full lock from #13199 at 2109709caad. The only change to the filtered mixed pool was 88 Polaris exclusions.
MIXED = (
    "rl-data/task-selection/big-mochi",
    "2026.12.14.14583276",
    "e03ad869de7e93ffafb362b1da037c10371144b8d1292d467e3e9b9cfbf80fdc",
)
MIXED_REF = f"big-mochi@{MIXED[1]}"
PARENT = "big-mochi@2026.12.14.7614012"


def scratch_prefix() -> str:
    """Only write experiment outputs under CoreWeave's bucket-root lifecycle rule."""
    prefix = os.environ["MARIN_PREFIX"].rstrip("/")
    if not prefix.startswith("s3://marin-us-east-08a/tmp/ttl=7d/") or ".." in prefix.split("/"):
        raise ValueError("Use a run-specific directory under the bucket-root seven-day prefix")
    return prefix


def selection(*, mixed: bool) -> ArtifactStep:
    if mixed:
        source = selection_artifact(MIXED_REF)
        # This branch retains the earlier parent lock so it can reproduce the single-turn results.
        if source.name != MIXED[0] or content_sha256(StoragePath(source.path())) != MIXED[2]:
            raise ValueError("Mixed input does not match the six-family lock")
        return source
    name, version, _ = SINGLE
    root = StoragePath(scratch_prefix()) / name / version
    return ArtifactStep.adopt(name, version, str(root), read_only=True)


def prepare(*, mixed: bool) -> None:
    if mixed:
        data = selection(mixed=True)
        counts = selection_summary(data)["training_family_counts"]
        assert "goedel" not in counts and counts["calibforge"] == 1283 and sum(counts.values()) == 68_652
        print("Validated", sum(counts.values()), "tasks.", MIXED[2])
        return
    name, version, expected_digest = SINGLE
    assert _BIG_MOCHI.tasks == PARENT
    source = selection_artifact(PARENT)
    root = StoragePath(source.path())
    summary = selection_summary(source)  # check the lock
    expected = dict(summary["training_family_counts"])
    assert expected.pop("goedel") == 940
    assert expected.pop("calibforge") == 1283
    assert sum(expected.values()) == 67_457
    families = pa.array(list(expected))
    target = StoragePath(selection(mixed=False).path())
    if not (target / SELECTION_SUMMARY_FILENAME).exists():
        for filename in ("train.parquet", SELECTION_MANIFEST_FILENAME):
            counts = Counter()
            graders = Counter()
            with (root / filename).open("rb") as src, (target / filename).open("wb") as dst:
                reader = pq.ParquetFile(src)
                with pq.ParquetWriter(dst, reader.schema_arrow, compression="zstd") as writer:
                    for batch in reader.iter_batches(batch_size=1024):
                        kept = batch.filter(pc.is_in(batch["family"], value_set=families))
                        # Hugging Face takes its batch size from the first Parquet row group.
                        if not len(kept):
                            continue
                        counts.update(kept["family"].to_pylist())
                        if filename == SELECTION_MANIFEST_FILENAME:
                            graders.update(kept["grader_kind"].to_pylist())
                        writer.write_batch(kept)
            assert counts == expected
        definition = dict(
            summary["selection_strata"],
            name=name.split("/")[-1],
            version=version,
            parent=dict(name="big-mochi", version=PARENT.split("@")[1], root=str(root)),
            task_files=["train.parquet"],
            active_files=["train.parquet"],
            family_quotas={},
            sampling="All training rows except CalibForge and Goedel",
        )
        (target / SELECTION_SUMMARY_FILENAME).write_text(
            json.dumps(
                dict(
                    selection_strata=definition,
                    training_family_counts=expected,
                    training_rows=sum(expected.values()),
                    grader_kind_counts={"train": graders},
                ),
                sort_keys=True,
            )
        )
    check = read_selection_manifest(str(target))
    assert check is not None and Counter(row.family for row in check.tasks.values()) == expected
    with (target / "train.parquet").open("rb") as f:
        meta = pq.ParquetFile(f).metadata
        assert meta.num_rows == sum(expected.values()) and all(
            meta.row_group(i).num_rows > 0 for i in range(meta.num_row_groups)
        )
    digest = content_sha256(target)
    assert digest == expected_digest
    print("Validated", len(check.tasks), "tasks.", digest)


if __name__ == "__main__":
    configure_coreweave_s3()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixed", action="store_true")
    prepare(mixed=parser.parse_args().mixed)
