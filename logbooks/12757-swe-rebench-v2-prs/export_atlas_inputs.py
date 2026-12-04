# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Export qualified native tasks with the smoke-tested solver allocation."""

import argparse
import base64
import gzip
import hashlib
import json
import tomllib
from pathlib import Path

import toml
from taskcompendium.identity import canonical_sha256

ROOT = Path("artifacts/issue-12757")
PANEL = ROOT / "atlas-sample"


def sample_input(row: dict, importer: str) -> dict:
    pilot = row["source"] == "exact-a-pilot"
    profile = "standard" if pilot else "one"
    key = row["instance_id"]
    source_path = ROOT / row["source"] / "specs" / profile / f"{key}.json"
    encoded = source_path.read_bytes()
    task = json.loads(encoded)
    original_id = task["id"]
    if task["labels"]["upstream_id"] != key:
        raise ValueError(f"Source mismatch: {key}")
    manifest = next(item for item in task["resources"]["verifier"] if item["path"] == "task.toml")
    data = tomllib.loads(base64.b64decode(manifest["source"]["content_base64"]).decode())
    env = data["environment"]
    env.update(cpus=1, memory_mb=4096)
    env["setup"]["timeout_sec"] = 3600.0
    if data["verifier"]["timeout_sec"] != 2400:
        raise ValueError(f"Unexpected verifier deadline: {key}")
    rendered = toml.dumps(data)
    if tomllib.loads(rendered) != data:
        raise ValueError(f"Manifest round-trip failed: {key}")
    manifest["source"]["content_base64"] = base64.b64encode(rendered.encode()).decode()
    task["execution_requirements"].update(cpus=1, memory_mb=4096)
    task["source"]["importer_revision"] = importer
    task["id"] = "swe-rebench-v2-prs-" + canonical_sha256(task["source"])
    return {
        "task": task,
        "instance_id": key,
        "control_task_id": original_id,
        "control_spec_sha256": hashlib.sha256(encoded).hexdigest(),
        "control_source": row["source"],
        "control_outcome": row["status"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--diagnostic-limit", type=int)
    args = parser.parse_args()
    qualification = json.loads((PANEL / "qualification.json").read_bytes())
    rows = qualification["candidates"]
    if args.diagnostic_limit:
        rows = rows[: args.diagnostic_limit]
    else:
        checkpoint = json.loads((PANEL / "control-checkpoint.json").read_bytes())
        if checkpoint["counts"] != qualification["counts"] or checkpoint["dispatch"]["in_flight"]:
            raise ValueError("Control checkpoint differs from the qualification ledger")
        if checkpoint["dispatch"]["queued_eligible"] or checkpoint["dispatch"]["waiting"]:
            raise ValueError("Controls still outstanding")
        if len(rows) < 100:
            raise ValueError(f"Only {len(rows)} qualifying rows")
    if len({row["instance_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate qualified PR")
    importer = "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    temporary = args.output.with_suffix(".partial")
    with temporary.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
        for row in sorted(rows, key=lambda item: item["instance_id"]):
            document = sample_input(row, importer)
            stream.write(json.dumps(document, separators=(",", ":")).encode() + b"\n")
    temporary.replace(args.output)
    print(f"Exported {len(rows)} native tasks to {args.output}")


if __name__ == "__main__":
    main()
