# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare all six single-turn families in Big Mochi. Preserve row order and the locked task digests."""

import json
import os
from collections import Counter

import pyarrow.compute as pc
import pyarrow.parquet as pq
from finestore.rl.strata import SELECTION_MANIFEST_FILENAME, SELECTION_SUMMARY_FILENAME, read_selection_manifest
from marin.execution.lazy import ArtifactStep
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.mochi_rl import _BIG_MOCHI
from experiments.post_training.rl_compose import selection_artifact, selection_summary
from experiments.post_training.task_sets import content_sha256

NAME = "datasets/mochi-rl/big-mochi-single-turn"
VERSION = "2026.12.14.91402"
PARENT = "big-mochi@2026.12.14.7614012"


def single_turn() -> ArtifactStep:
    root = StoragePath(os.environ["MARIN_PREFIX"]) / NAME / VERSION
    return ArtifactStep.adopt(NAME, VERSION, str(root), read_only=True)


def prepare() -> None:
    assert _BIG_MOCHI.tasks == PARENT
    source = selection_artifact(PARENT)
    root = StoragePath(source.path())
    summary = selection_summary(source)  # check the lock
    expected = dict(summary["training_family_counts"])
    assert expected.pop("calibforge") == 1283
    assert sum(expected.values()) == 68397
    target = StoragePath(single_turn().path())
    if not (target / SELECTION_SUMMARY_FILENAME).exists():
        for filename in ("train.parquet", SELECTION_MANIFEST_FILENAME):
            counts = Counter()
            graders = Counter()
            with (root / filename).open("rb") as src, (target / filename).open("wb") as dst:
                reader = pq.ParquetFile(src)
                with pq.ParquetWriter(dst, reader.schema_arrow, compression="zstd") as writer:
                    for batch in reader.iter_batches(batch_size=1024):
                        kept = batch.filter(pc.not_equal(batch["family"], "calibforge"))
                        counts.update(kept["family"].to_pylist())
                        if filename == SELECTION_MANIFEST_FILENAME:
                            graders.update(kept["grader_kind"].to_pylist())
                        writer.write_batch(kept)
            assert counts == expected
        definition = dict(
            summary["selection_strata"],
            name=NAME.split("/")[-1],
            version=VERSION,
            parent=dict(name="big-mochi", version=PARENT.split("@")[1], root=str(root)),
            task_files=["train.parquet"],
            active_files=["train.parquet"],
            family_quotas={},
            sampling="All training rows except CalibForge",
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
    print("Validated", len(check.tasks), "tasks.", content_sha256(target))


if __name__ == "__main__":
    configure_coreweave_s3()
    prepare()
