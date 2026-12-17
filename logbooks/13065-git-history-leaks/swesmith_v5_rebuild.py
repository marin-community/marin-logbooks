# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the base-only swesmith-verifier-repaired-v5 release.

Source: open-athena/swesmith-verifier-repaired-v5-0bfcd894-taskspec-20261124g
at aab66e36193afed777ceea90bf04e2001f2cf11e.
Output: open-athena/swesmith-verifier-repaired-v5-base-only-20261215-v1 at
ca34178e05a9b2df477d51acdde2f8fdcf1c074d (7,016 rows, SHA-256
bf5f062e61a0ad29199587c0e23ea54c27bb265d8fa0037c9409e1fa327b9f71).

The released bootstrap cloned the task branch from a depth-two mirror and left
an origin remote pointing at the SWE-smith repository, so HEAD~1 held the
reference implementation and the deleted tests. The rebuild replaces that
checkout with a depth-one fetch of the bug commit into an empty /testbed.

Run it in a region that holds the source Parquet, never on a laptop:

    uv run --package marin-core python swesmith_v5_rebuild.py <source> <destination>
"""

import argparse
import base64
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq
from taskcompendium.models import TaskSpec

SOURCE_SHA256 = "15b261227faed418d83b27501310a275e4467afc6b3c5d7c56e3b0d1e9546e58"
VERIFIER_GRADING_PATH = "environment/long-loop-swe/grading.py"
BUILD_GRADING_PATH = "long-loop-swe/grading.py"

_LEGACY_CHECKOUT = (
    "    checked(\n"
    "        command(\n"
    '            ["git", "clone", "--no-local", "--single-branch", "--branch", "task-bug", str(repo), str(WORKSPACE)],\n'
    "            cwd=TRUST,\n"
    "            timeout=pins.setup_timeout,\n"
    "        )\n"
    "    )\n"
    '    checked(git(WORKSPACE, "checkout", "-B", pins.branch, pins.bug))\n'
    '    checked(git(WORKSPACE, "remote", "set-url", "origin", pins.repository))'
)

_BASE_ONLY_CHECKOUT = (
    "    WORKSPACE.mkdir(parents=True, exist_ok=True)\n"
    '    checked(git(WORKSPACE, "init", "-q"))\n'
    "    checked(\n"
    "        git(\n"
    "            WORKSPACE,\n"
    '            "fetch",\n'
    '            "-q",\n'
    '            "--depth=1",\n'
    '            "--no-tags",\n'
    '            "--no-write-fetch-head",\n'
    '            "--no-recurse-submodules",\n'
    "            repo.as_uri(),\n"
    '            f"{pins.bug}:refs/heads/{pins.branch}",\n'
    "            timeout=pins.setup_timeout,\n"
    "        )\n"
    "    )\n"
    '    checked(git(WORKSPACE, "checkout", "-q", pins.branch))'
)

_FORBIDDEN_WORKSPACE_GIT_RE = re.compile(r'"clone"|"set-url"')


def repair_grading_script(source: str) -> str:
    """Replace the workspace clone of the task branch with a depth-one fetch of pins.bug."""
    count = source.count(_LEGACY_CHECKOUT)
    if count != 1:
        raise ValueError(f"Expected exactly one legacy swesmith-v5 checkout block, found {count}")
    repaired = source.replace(_LEGACY_CHECKOUT, _BASE_ONLY_CHECKOUT, 1)
    if _FORBIDDEN_WORKSPACE_GIT_RE.search(repaired):
        raise ValueError("Repaired swesmith-v5 grading.py still contains a clone or remote set-url call")
    return repaired


def _rewrite_inline_resource(resource: dict) -> str:
    source = resource["source"]
    original = base64.b64decode(source["content_base64"], validate=True).decode()
    repaired = repair_grading_script(original)
    source["content_base64"] = base64.b64encode(repaired.encode()).decode()
    return repaired


def repaired_row(row: dict) -> dict:
    """Rewrite grading.py in both verifier resources and docker_build files, preserving task identity."""
    encoded = row["task_spec"]
    if hashlib.sha256(encoded.encode()).hexdigest() != row["task_sha256"]:
        raise ValueError(f"Task checksum mismatch at {row['path']}")
    task = json.loads(encoded)
    verifier_matches = [r for r in task["resources"]["verifier"] if r["path"] == VERIFIER_GRADING_PATH]
    if len(verifier_matches) != 1:
        raise ValueError(f"Expected one {VERIFIER_GRADING_PATH} in verifier resources at {row['path']}")
    repaired_verifier = _rewrite_inline_resource(verifier_matches[0])

    build = task["environment_requirements"].get("docker_build") or {}
    build_matches = [f for f in build.get("files", []) if f["path"] == BUILD_GRADING_PATH]
    if len(build_matches) != 1:
        raise ValueError(f"Expected one {BUILD_GRADING_PATH} in docker_build files at {row['path']}")
    repaired_build = _rewrite_inline_resource(build_matches[0])
    if repaired_build != repaired_verifier:
        raise ValueError(f"Verifier and docker_build grading.py diverged at {row['path']}")

    updated = json.dumps(task, ensure_ascii=False)
    TaskSpec.model_validate_json(updated)
    return {**row, "task_spec": updated, "task_sha256": hashlib.sha256(updated.encode()).hexdigest()}


def repair_release(source: Path, destination: Path, *, batch_size: int = 100) -> None:
    """Write the complete repaired Parquet file and refuse to overwrite an existing release."""
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Input differs from the pinned swesmith-verifier-repaired-v5 tasks.parquet")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing release file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    parquet_file = pq.ParquetFile(source)
    schema = parquet_file.schema_arrow
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
        with pq.ParquetWriter(tmp_path, schema) as writer:
            for batch in parquet_file.iter_batches(batch_size=batch_size):
                repaired = [repaired_row(row) for row in batch.to_pylist()]
                writer.write_table(pa.Table.from_pylist(repaired, schema=schema))
        os.link(tmp_path, destination)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the pinned swesmith-verifier-repaired-v5 tasks.parquet")
    parser.add_argument("destination", type=Path, help="Output path for the repaired tasks.parquet")
    args = parser.parse_args()
    repair_release(args.source, args.destination)


if __name__ == "__main__":
    main()
