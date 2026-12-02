# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze the observed all-family closure target through Doom's existing publisher."""

import argparse
import hashlib
import json
from collections import Counter

from native_baseline import ATTEMPT, SEEDS, SOURCE, VALIDATION_SHA256
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import parquet_rows

from experiments.post_training.mochi_doom_ftpo.cohorts import publish_task_files
from experiments.post_training.rl_compose import selection_artifact
from experiments.post_training.structure_closure.launch import NATIVE_TASKS, TARGET_TASKS
from experiments.post_training.task_curation import publish_once


def digest(path: StoragePath) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(report_uri: str) -> None:
    report_bytes = StoragePath(report_uri).read_bytes()
    report = json.loads(report_bytes)
    if (
        report["source_commit"] != SOURCE
        or report["attempt_id"] != ATTEMPT
        or report["validation"]["sha256"] != VALIDATION_SHA256
        or set(report["seeds"]) != {str(seed) for seed in SEEDS}
    ):
        raise ValueError("Baseline report does not identify the reviewed native run")
    parent = selection_artifact(NATIVE_TASKS)
    target = selection_artifact(TARGET_TASKS)
    parent_root = StoragePath(parent.path())
    target_root = StoragePath(target.path())
    summary = json.loads((parent_root / "summary.json").read_text())
    files = {
        name: list(parquet_rows(parent_root / f"{name}.parquet")) for name in ("train", "validation", "full_validation")
    }
    families = set(summary["training_family_counts"])
    # This measured baseline has no ceiling family. Any other outcome needs a new selection decision/version.
    if report["excluded_syntax_families"] or set(report["target_families"]) != families:
        raise ValueError("This freeze is only for the measured all-family target")
    for seed in SEEDS:
        result = report["seeds"][str(seed)]
        if (
            result["rows"] != 14784
            or result["verified"] != 14784
            or result["prompt_token_mismatches"]
            or result["native_score_mismatches"]
            or any(result["families"][family]["syntax_failures"] <= 0 for family in families)
        ):
            raise ValueError("Baseline report does not support the measured all-family target")
    if len(files["train"]) != 59094 or len(files["full_validation"]) != 14784:
        raise ValueError("Native source selection coverage changed")
    report_sha256 = hashlib.sha256(report_bytes).hexdigest()
    recipe = {
        **summary["recipe"],
        "baseline": {"uri": report_uri, "sha256": report_sha256, "source_commit": SOURCE, "attempt_id": ATTEMPT},
        "target_status": {family: "target" for family in sorted(families)},
        "excluded_syntax_families": [],
        "all_native_rows_retained": True,
        "exclusions": [
            {
                "uri": str(parent_root / "full_validation.parquet"),
                "version": parent.version,
                "rows": 14784,
                "format": "task_spec",
            }
        ],
    }
    publish_task_files(
        target_root,
        target.name.rsplit("/", 1)[-1],
        target.version,
        files,
        recipe,
        "Three-seed baseline selects every family; all frozen training rows and controls retained",
    )
    file_hashes = {}
    for name in files:
        source_digest = digest(parent_root / f"{name}.parquet")
        target_digest = digest(target_root / f"{name}.parquet")
        if source_digest != target_digest:
            raise ValueError(f"Target {name} differs from the unchanged native task rows")
        file_hashes[f"{name}.parquet"] = target_digest
    receipt = {
        "parent": NATIVE_TASKS,
        "target": TARGET_TASKS,
        "baseline_report": {"uri": report_uri, "sha256": report_sha256},
        "summary_sha256": digest(target_root / "summary.json"),
        "file_sha256": file_hashes,
        "training_rows": len(files["train"]),
        "validation_rows": len(files["full_validation"]),
        "training_family_counts": dict(Counter(row["family"] for row in files["train"])),
        "byte_identical_task_files": True,
        "source_task_overlap": summary["recipe"]["source_task_overlap"],
    }
    publish_once(
        target_root, {"selection-binding.json": (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()}
    )


if __name__ == "__main__":
    configure_coreweave_s3()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", required=True)
    freeze(parser.parse_args().baseline_report)
