# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the base-only GAIR OpenSWE openswe_oss release.

Source: open-athena/tasktrove-gair-openswe-oss-qc-drop-20261207-v1 at
3fcf18750b228034b408da396d9b5c80fe0f0e9a.
Output: open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1 at
f63e303750661a9172c1bbf9921c3fefab24ab78 (36,715 rows, SHA-256
d488ca24d5545056b79586228e320a7663e61b0c9b37ae32c81c781a66a5d5ab).

Each task's repository image stage used to clone the whole upstream repository
and check out the base commit, so the merged fix stayed readable in the image's
/testbed/.git together with its origin remote. The rebuild fetches the base
commit and its ancestry into an empty repository with no configured remote.

Run it in a region that holds the source Parquet, never on a laptop:

    uv run --package marin-core python openswe_oss_rebuild.py <source> <destination>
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

SOURCE_SHA256 = "c4174b10b9f6a5f900985517e21350de28f3c6eb0a3156c5e89a45ddd72c994f"
REPO_DOCKERFILE_PATH = "environment/repository/Dockerfile"

_CLONE_RE = re.compile(
    r"^RUN git clone (?P<url>https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?) "
    r"repo && git -C repo checkout (?P<base>[a-f0-9]{40})$",
    re.MULTILINE,
)
_GIT_CLONE_RE = re.compile(r"\bgit\s+clone\b")


def repair_repository_dockerfile(dockerfile: str) -> str:
    """Rewrite environment/repository/Dockerfile to fetch only the base commit and its ancestry with no remote."""
    matches = list(_CLONE_RE.finditer(dockerfile))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one openswe_oss git clone line, found {len(matches)}")
    match = matches[0]
    url = match["url"]
    base = match["base"]
    replacement = (
        f"RUN git init -q repo && "
        f"git -C repo fetch --no-write-fetch-head --no-recurse-submodules {url} {base}:refs/heads/base && "
        f"git -C repo checkout -q --detach {base}"
    )
    repaired = dockerfile[: match.start()] + replacement + dockerfile[match.end() :]
    if _GIT_CLONE_RE.search(repaired):
        raise ValueError("Repaired openswe_oss repository Dockerfile still contains a git clone command")
    return repaired


def repaired_row(row: dict) -> dict:
    """Rewrite environment/repository/Dockerfile to fetch only the pinned base commit."""
    encoded = row["task_spec"]
    if hashlib.sha256(encoded.encode()).hexdigest() != row["task_sha256"]:
        raise ValueError(f"Task checksum mismatch at {row['path']}")
    task = json.loads(encoded)
    matches = [r for r in task["resources"]["verifier"] if r["path"] == REPO_DOCKERFILE_PATH]
    if len(matches) != 1:
        raise ValueError(f"Expected one {REPO_DOCKERFILE_PATH} in verifier resources at {row['path']}")
    source = matches[0]["source"]
    original = base64.b64decode(source["content_base64"], validate=True).decode()
    repaired = repair_repository_dockerfile(original)
    source["content_base64"] = base64.b64encode(repaired.encode()).decode()

    updated = json.dumps(task, ensure_ascii=False)
    TaskSpec.model_validate_json(updated)
    return {**row, "task_spec": updated, "task_sha256": hashlib.sha256(updated.encode()).hexdigest()}


def repair_release(source: Path, destination: Path, *, batch_size: int = 200) -> None:
    """Write the complete repaired Parquet file and refuse to overwrite an existing release."""
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Input differs from the pinned openswe_oss tasks.parquet")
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
    parser.add_argument("source", type=Path, help="Path to the pinned openswe_oss tasks.parquet")
    parser.add_argument("destination", type=Path, help="Output path for the repaired tasks.parquet")
    args = parser.parse_args()
    repair_release(args.source, args.destination)


if __name__ == "__main__":
    main()
