# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Propose a repository-grouped split from a sealed agentic source, without sampling model outcomes."""

import argparse
import base64
import hashlib
import json
import re
import shlex
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from agentic_source_inventory import SOURCE, SOURCE_ROWS, SOURCE_SHA256
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.transfer import copy
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.tasktrove.repository_pytest import SWESMITH_REPOSITORY

SPLIT_NAMESPACE = "mochi-sc-agentic-repo-v1"
PANEL_CASES = 512


def repository_evidence(task: TaskSpec) -> dict:
    texts = list(task.environment_requirements.setup_commands)
    bootstrap_digests = []
    for command in task.environment_requirements.setup_commands:
        arguments = shlex.split(command)
        if len(arguments) != 6 or arguments[:5] != ["python3", "-I", "-S", "/opt/long-loop-swe/grading.py", "bootstrap"]:
            continue
        # This sealed source stores its repository in the bootstrap's encoded
        # JSON argument. Decode data only; never execute the command or inspect
        # reference/solution fields for grouping or model-visible context.
        payload = json.loads(base64.b64decode(arguments[5], validate=True))
        repository = payload["repository"]
        if not isinstance(repository, str):
            raise ValueError("Bootstrap repository must be a URL")
        texts.append(repository)
        bootstrap_digests.append(hashlib.sha256(command.encode()).hexdigest())
    texts.extend(event.content for event in task.context.events if isinstance(event, TextMessage))
    resources = [*task.resources.all, *task.resources.worker, *task.resources.verifier]
    if task.environment_requirements.docker_build is not None:
        resources.extend(task.environment_requirements.docker_build.files)
    for resource in resources:
        path = Path(resource.path.lower())
        setup_script = ("setup" in path.name or "install" in path.name) and path.suffix in {
            ".sh",
            ".py",
            ".toml",
            ".json",
        }
        if setup_script or path.name in {"dockerfile", "instruction.md"}:
            texts.append(resource_bytes(resource).decode("utf-8"))
    mirrors = set()
    for text in texts:
        for match in SWESMITH_REPOSITORY.finditer(text):
            mirror = match["repo"].strip("\"'(),;").removesuffix(".git")
            if re.fullmatch(r"[A-Za-z0-9_.-]+", mirror):
                mirrors.add(mirror)
    # Mirrors in the maintained source use owner__project.snapshot. Coarsening at
    # the first dot also groups dotted project names, so it can merge projects
    # but cannot split two snapshots of the same project across the partitions.
    groups = {mirror.partition(".")[0] for mirror in mirrors if "__" in mirror}
    unambiguous = len(groups) == 1 and all(
        "__" in mirror and re.search(r"\.[0-9a-f]{7,40}$", mirror) for mirror in mirrors
    )
    return {
        "mirrors": sorted(mirrors),
        "bootstrap_command_sha256": bootstrap_digests,
        "repository_group": next(iter(groups)) if unambiguous else None,
    }


def partition(repository_group: str) -> str:
    digest = hashlib.sha256(f"{SPLIT_NAMESPACE}/{repository_group}".encode()).hexdigest()
    return "heldout" if int(digest[:16], 16) % 5 == 0 else "train"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-uri", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    with tempfile.TemporaryDirectory(prefix="mochi-repository-split-") as temporary:
        stage = Path(temporary)
        source = stage / "source.parquet"
        copy(SOURCE + "/agentic-train.parquet", str(source))
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            while chunk := stream.read(2**20):
                digest.update(chunk)
        if digest.hexdigest() != SOURCE_SHA256:
            raise ValueError("Source differs from the sealed maintained inventory")
        parquet = pq.ParquetFile(source)
        if parquet.metadata.num_rows != SOURCE_ROWS:
            raise ValueError("Unexpected source row count")
        rows = []
        structure_examples = []
        excluded = []
        panels = {"train": [], "heldout": []}
        for batch in parquet.iter_batches(batch_size=64, columns=["task_spec"]):
            for serialized in batch.column(0).to_pylist():
                task = TaskSpec.model_validate_json(serialized)
                if len(structure_examples) < 3:
                    structure_examples.append(
                        {
                            "task_id": task.id,
                            "context_event_types": [event.type for event in task.context.events],
                            "setup_command_sha256": [
                                hashlib.sha256(command.encode()).hexdigest()
                                for command in task.environment_requirements.setup_commands
                            ],
                            "resources": {
                                group: [resource.path for resource in getattr(task.resources, group)]
                                for group in ("all", "worker", "verifier")
                            },
                            "actor_build_files": (
                                [resource.path for resource in task.environment_requirements.docker_build.files]
                                if task.environment_requirements.docker_build is not None
                                else []
                            ),
                        }
                    )
                evidence = repository_evidence(task)
                if evidence["repository_group"] is None:
                    excluded.append({"task_id": task.id, **evidence})
                    continue
                split = partition(evidence["repository_group"])
                record = {
                    "task_id": task.id,
                    "source": task.source.model_dump(mode="json"),
                    "source_identity": hashlib.sha256(task.source.model_dump_json().encode()).hexdigest(),
                    "source_task_spec_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
                    "split": split,
                    **evidence,
                }
                rows.append(record)
                panels[split].append({"task_spec": task.model_dump_json(), "task_id": task.id})
        groups = {split: {row["repository_group"] for row in rows if row["split"] == split} for split in panels}
        assert not groups["train"] & groups["heldout"]
        identifiers = {split: {row["task_id"] for row in panels[split]} for split in panels}
        assert not identifiers["train"] & identifiers["heldout"]
        source_ids = {split: {row["source_identity"] for row in rows if row["split"] == split} for split in panels}
        assert not source_ids["train"] & source_ids["heldout"]
        panel = sorted(
            identifiers["heldout"],
            key=lambda identity: hashlib.sha256(f"holdout-panel-v1/{identity}".encode()).hexdigest(),
        )[:PANEL_CASES]
        qualification = sorted(
            identifiers["train"],
            key=lambda identity: hashlib.sha256(f"train-qualification-v1/{identity}".encode()).hexdigest(),
        )[:32]
        files = {}
        for split, data in panels.items():
            if not data:
                continue
            path = stage / f"source-{split}.parquet"
            pq.write_table(pa.Table.from_pylist(data), path)
            files[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        result = {
            "structure_examples": structure_examples,
            "source_uri": SOURCE,
            "source_sha256": SOURCE_SHA256,
            "namespace": SPLIT_NAMESPACE,
            "normalization": "Conservative owner__project prefix before first dot; retain mirror evidence for review",
            "counts": dict(Counter(row["split"] for row in rows)),
            "repository_counts": {key: len(value) for key, value in groups.items()},
            "excluded": excluded,
            "rows": rows,
            "files": files,
            "holdout_panel_case_ids": panel,
            "holdout_panel_requested_cases": PANEL_CASES,
            "training_qualification_case_ids": qualification,
            "eval_seeds": [42, 43, 44],
            "repository_overlap": [],
            "task_id_overlap": [],
            "source_identity_overlap": [],
            "baseline_failures_measured": False,
            "protocol_tasks_built": False,
            "auditor_review_passed": False,
            "interpretation": (
                "Candidate source allocation only; original SWE graders are not first-turn protocol graders"
            ),
        }
        manifest = stage / "manifest.json"
        manifest.write_text(json.dumps(result, indent=2) + "\n")
        if sum(path.stat().st_size for path in stage.glob("source-*.parquet")) + manifest.stat().st_size > 2 * 2**30:
            raise ValueError("Candidate output exceeds2GiB")
        for name in [*files, "manifest.json"]:
            copy(str(stage / name), args.output_uri.rstrip("/") + "/" + name)
        if len(panel) < PANEL_CASES or len(qualification) < 32:
            raise ValueError("Source allocation is insufficient; manifest preserved for provenance diagnosis")


if __name__ == "__main__":
    main()
