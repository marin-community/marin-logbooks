# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Package the frozen xgcm rows with the shared-base converter pinned in the notebook."""

import base64
import hashlib
import json
import subprocess
import tempfile
import zlib
from pathlib import Path

import tomlkit
from inventory import ATLAS, HERE, OUT, REPO, SUPPLEMENT
from taskcompendium.harbor import shared_source
from taskcompendium.harbor.native_package import validate_native_package, write_native_task
from taskcompendium.identity import canonical_sha256
from taskcompendium.integrity import SharedDependencyState
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.datasets.native_harbor import native_task
from experiments.post_training.task_curation.datasets.swe_rebench_v2 import convert

DATASET = "nebius/SWE-rebench-V2-PRs"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def package(item, row, importer, *, language="python", cpus=4, memory_mb=8192):
    repo = item.get("repo", item.get("repository", REPO)).casefold()
    if row["repo"].casefold() != repo or row["install_config"]["log_parser"] != item.get("log_parser", "parse_log_pytest"):
        raise ValueError("Expected the frozen repository and declared test parser")
    paths = shared_source.patch_paths(row["test_patch"])
    if not paths or not row["patch"].strip():
        raise ValueError("Missing patch or test paths")
    flat = dict(
        row,
        **{k: row["install_config"][k] for k in ("test_cmd", "install", "log_parser")},
        workdir="/" + row["repo"].split("/")[1],
        language=language,
        test_files=paths,
        tags=[],
        quality_flags=[],
    )
    base = convert.row_base(flat)
    group = convert.groups.GROUP_BY_BASE[base]
    image = convert.base_image(convert.HERE / "inputs" / "base-image-bindings.json", group.group_id)
    cfg = convert.family_config(flat)
    setup = convert.setup_command(flat, base, group)
    manifest = tomlkit.parse(convert.task_toml(flat, base, group, setup))
    manifest["environment"]["cpus"] = cpus
    manifest["environment"]["memory_mb"] = memory_mb
    manifest["metadata"]["author_name"] = "SWE-rebench V2-PRs (Nebius)"
    del manifest["metadata"]["author_email"]
    manifest["metadata"]["source_dataset"] = DATASET
    manifest["metadata"]["source_revision"] = SUPPLEMENT
    # Only redirect executable paths. Preserve all patch bytes and upstream prompt text.
    original_workdir = flat["workdir"]
    flat["workdir"] = convert.WORKSPACE
    flat["test_cmd"] = cfg["test_cmd"]
    files = {
        **convert.task_files.solution_files(flat),
        **convert.task_files.verifier_files(flat),
        "task.toml": tomlkit.dumps(manifest),
        "instruction.md": row["problem_statement"],
        "environment/Dockerfile": convert.dockerfile(group, image),
        "tests/config.json": json.dumps(cfg, ensure_ascii=False, indent=1) + "\n",
    }
    files = {k: v.encode() for k, v in files.items()}
    contract = shared_source.harden_shared_source(
        files, profile=convert.swe_rebench_profile(), dependency_state=SharedDependencyState.AGENT_MUTABLE
    )
    digest = sha(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())
    decoded = {
        "files": {k: base64.b64encode(v).decode() for k, v in files.items()},
        "file_metadata": {k: {"mode": "0755" if k.endswith(".sh") else "0644", "mtime_ns": 0} for k in files},
        "directory_metadata": {},
        "archive_links": {},
        "archive_sha256": digest,
    }
    source = Source(
        dataset=DATASET, revision=SUPPLEMENT, row=f"{item['shard']}:{item['row']}", importer_revision=importer
    )
    task_id = "swe-rebench-v2-prs-" + canonical_sha256(source.model_dump())
    task = native_task(RawRow(task_id, source, decoded), ConversionContext({}, None))
    if not isinstance(task, TaskSpec):
        raise ValueError(task)
    task = task.model_copy(
        update={
            "integrity_contract": contract,
            "labels": {
                **task.labels,
                "upstream_id": item["instance_id"],
                "shared_base": image,
                "adapter_revision": ATLAS,
            },
        }
    )
    encoded = task.model_dump_json()
    task = TaskSpec.model_validate_json(encoded)
    validate_native_package(task)
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        target = Path(temp) / "task"
        write_native_task(task, target)
        members = {p.relative_to(target).as_posix(): p.read_bytes() for p in target.rglob("*") if p.is_file()}
        assert members == files
        protected = json.loads(zlib.decompress(members[shared_source.SOURCE_ARCHIVE]))["tests"]
        assert bytes.fromhex(protected["test.patch"]) == row["test_patch"].encode()
        recovered = json.loads(bytes.fromhex(protected["config.json"]))
        assert recovered == cfg and recovered["test_cmd"] == convert.to_workspace(row["install_config"]["test_cmd"], original_workdir)
        assert members["instruction.md"].endswith(row["problem_statement"].encode())
        assert members["solution/gold.patch"] == row["patch"].encode()
        assert not task.resources.worker and not task.resources.all
        for name in ("tests/test.sh", "solution/solve.sh"):
            subprocess.run(["bash", "-n", target / name], check=True)
    return encoded, dict(
        instance_id=item["instance_id"],
        task_id=task_id,
        row_sha256=digest,
        taskspec_sha256=sha(encoded.encode()),
        test_patch_sha256=sha(row["test_patch"].encode()),
        base_image=image,
        fail_to_pass=len(row["FAIL_TO_PASS"]),
        pass_to_pass=len(row["PASS_TO_PASS"]),
        test_files=paths,
    )


def main():
    importer = "sha256:" + sha(Path(__file__).read_bytes())
    records = []
    specs = OUT / "specs"
    specs.mkdir(exist_ok=True)
    for item in json.loads((HERE / "pilot.json").read_text())["sample"]:
        key = item["instance_id"]
        row = json.loads((OUT / "rows" / f"{key}.json").read_text())
        encoded, record = package(item, row, importer)
        (specs / f"{key}.json").write_text(encoded)
        records.append(record)
    (HERE / "packaging.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Round-tripped {len(records)} native TaskSpecs")


if __name__ == "__main__":
    main()
