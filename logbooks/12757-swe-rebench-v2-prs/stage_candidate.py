# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage the reviewed candidate with both the replayed native spec and main's Harbor importer."""

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from inventory import OUT
from taskcompendium.identity import canonical_sha256
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, lower_package
from taskcompendium.models import Source, TaskSpec

MAIN_CHECKOUT = "e6e2fd1ff17365b38bff6da29d2788960b271199"
CANDIDATE = "xgcm__xgcm-456"


def stage(key, output, root):
    results = json.loads((output / "control-summary.json").read_text())
    row = next(item for item in results["rows"] if item["instance_id"] == key)
    if not row["mechanical_pass"]:
        raise ValueError("Both repeated controls and their per-test observations must pass")
    root.mkdir(exist_ok=True, parents=True)
    native = pq.read_table(output / "mechanically-verified.parquet", filters=[("instance_id", "=", key)])
    assert native.num_rows == 1
    pq.write_table(native, root / "native-candidate.parquet")
    episode = json.loads(native.column("task_spec")[0].as_py())
    evidence = OUT / row["controls"][0]["evidence"]
    package = evidence.parent.parent / "task"
    config = tomllib.loads((package / "task.toml").read_text())
    recipe = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    importer = canonical_sha256({"checkout": MAIN_CHECKOUT, "recipe": recipe, "native_task_id": episode["id"]})
    source = Source.model_validate({**episode["source"], "importer_revision": importer})
    local_id = "swe-rebench-v2-prs-" + canonical_sha256(source.model_dump())
    candidate = lower_package(
        package,
        task_id=local_id,
        source=source,
        rule=PackageTests(),
        image_digests={},
        job=JobSettings(agent_user=config["agent"]["user"], setup_timeout=config["environment"]["setup"]["timeout_sec"]),
    )
    version = candidate.task.model_dump_json()
    assert TaskSpec.model_validate_json(version).id == local_id
    data = [{"id": local_id, "task_spec": version, "episode_inputs": candidate.episode.model_dump_json()}]
    pq.write_table(pa.Table.from_pylist(data), root / "main-import-candidate.parquet")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "upstream_id": key,
                "native_task_id": episode["id"],
                "native_harbor_checksum": row["controls"][0]["task_checksum"],
                "native_control_evidence": [c["evidence"] for c in row["controls"]],
                "main_import_task_id": local_id,
                "main_commit": MAIN_CHECKOUT,
                "main_import_runtime_controls": 0,
                "formal_curation_admitted": False,
                "parquet_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.parquet")},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scipy-repair", action="store_true")
    source.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    if args.extension:
        output = OUT / "extension"
        candidates = pq.read_table(output / "curation-candidates.parquet", columns=["instance_id"])
        variants = {"setup_repaired": [OUT / "scipy-repair" / "curation-handoff"], "original": []}
        for key in candidates.column("instance_id").to_pylist():
            directory = output / "curation-handoff" / key
            stage(key, OUT if key == CANDIDATE else output, directory)
            variants["original"].append(directory)
        handoffs = []
        for variant, directories in variants.items():
            for directory in directories:
                manifest = json.loads((directory / "manifest.json").read_text())
                for name, digest in manifest["parquet_sha256"].items():
                    assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
                handoffs.append({"variant": variant, "directory": str(directory.relative_to(OUT)), **manifest})
        (output / "curation-index.json").write_text(json.dumps(handoffs, indent=2) + "\n")
    else:
        output = OUT / "scipy-repair" if args.scipy_repair else OUT
        stage(CANDIDATE, output, output / "curation-handoff")
