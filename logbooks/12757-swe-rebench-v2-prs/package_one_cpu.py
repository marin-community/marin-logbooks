# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Produce the matched one-core packages and verify every Harbor file against the two-core trial."""

import json
import tempfile
from pathlib import Path

from fetch_exact_a import PANEL, check_row
from package_exact_a import runtime_language
from package_pilot import package, sha
from taskcompendium.harbor.native_package import write_native_task
from taskcompendium.models import TaskSpec


def files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def main():
    manifest = json.loads((PANEL / "manifest.json").read_bytes())
    destination = PANEL / "specs" / "one"
    destination.mkdir(exist_ok=True)
    importer = "sha256:" + sha(Path(__file__).read_bytes() + Path(__file__).with_name("package_pilot.py").read_bytes())
    for index, item in enumerate(manifest["sample"]):
        key = item["instance_id"]
        if key not in manifest["audit_and_resource_subset"]:
            continue
        row = json.loads((PANEL / "rows" / (key + ".json")).read_bytes())
        assert check_row(row, item)
        encoded, _ = package(
            item,
            row,
            importer,
            language=runtime_language(item["base_image_name"], item["log_parser"]),
            cpus=1,
            memory_mb=4096,
        )
        spec = TaskSpec.model_validate_json(encoded)
        name = f"p12757a{index:03}sm-{key.rsplit('-', 1)[1]}-nop-1"
        previous = files(PANEL / "replay" / name / "task")
        toml = Path("task.toml")
        assert previous[toml].count(b"\ncpus = 2\n") == 1
        previous[toml] = previous[toml].replace(b"\ncpus = 2\n", b"\ncpus = 1\n")
        with tempfile.TemporaryDirectory(dir=PANEL) as work:
            target = Path(work) / "task"
            write_native_task(spec, target)
            assert files(target) == previous, key
        (destination / (key + ".json")).write_text(encoded)
    assert {p.stem for p in destination.glob("*.json")} == set(manifest["audit_and_resource_subset"])
    print("Verified all ten packaged tasks against the exact two-core Harbor inputs.")


if __name__ == "__main__":
    main()
