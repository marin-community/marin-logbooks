# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build the branch-local Atlas inventory from the sealed supplement export."""

import argparse
import base64
import gzip
import json

from finestore.rl.curation import ActorCensusInput
from marin.execution.artifact import ArtifactRecord, result_type_name, write_record
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.harbor.native_package import validate_native_package
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.admission_inventory import inventory_population
from experiments.post_training.task_curation.daytona_census import native_shapes
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.lexical_contamination import RENDERER_VERSION, write_text_population
from experiments.post_training.task_curation.sample_qc import panel_task_runtimes

SOURCE = "nebius/SWE-rebench-V2-PRs"
REVISION = "fbf0ecf50f268d5344149e2f0097db6bede83737"


def build_inventory(input_url: str, output: str) -> None:
    root = StoragePath(output)
    if root.exists():
        raise FileExistsError(output)
    population_path = str(root / "population")
    importers = set()
    outcomes = {}

    def documents():
        with StoragePath(input_url).open("rb") as raw, gzip.GzipFile(fileobj=raw) as bundle:
            for line in bundle:
                row = json.loads(line)
                task = TaskSpec.model_validate(row.pop("task"))
                validate_native_package(task)
                if (task.source.dataset, task.source.revision) != (SOURCE, REVISION):
                    raise ValueError(f"Unexpected source for {task.id}")
                importers.add(task.source.importer_revision)
                if task.id in outcomes:
                    raise ValueError(f"Duplicate task ID: {task.id}")
                outcomes[task.id] = row
                resource = next(entry for entry in task.resources.verifier if entry.path == "task.toml")
                runtime = native_shapes(base64.b64decode(resource.source.content_base64))
                yield task.model_dump(mode="json"), runtime

    files = write_text_population(documents(), population_path)
    if files.raw_task_count != files.task_count or len(importers) != 1:
        raise ValueError("Duplicate contracts or mixed solver profiles require reconciliation")
    version = importers.pop()
    population = SourceTextPopulation(
        path=population_path,
        source_id=SOURCE,
        dataset_id=SOURCE,
        dataset_revision=REVISION,
        source_version=version,
        converter_revision=version,
        text_renderer_version=RENDERER_VERSION,
        task_count=files.task_count,
        text_sha256=files.text_sha256,
        task_specs_sha256=files.task_specs_sha256,
        main_output_dir=files.main_output_dir,
        specs_output_dir=files.specs_output_dir,
        within_source_dedup={
            "raw_count": files.raw_task_count,
            "unique_count": files.task_count,
            "within_source_duplicates": 0,
            "drop_manifest_uri": files.drop_manifest_uri,
        },
        converter_rejections={},
        admission_rejections={},
    )
    write_record(
        ArtifactRecord(
            output_path=population.path,
            result_type=result_type_name(type(population)),
            result=population.result_payload(),
        )
    )
    binding = ActorCensusInput(
        dataset_id=SOURCE,
        dataset_revision=REVISION,
        converter_version=version,
        converter_revision=version,
        measured_tasks=population.task_count,
        task_specs_sha256=population.task_specs_sha256,
        evidence_url=str(root / "control-binding.json"),
    )
    (root / "control-binding.json").write_text(binding.model_dump_json())
    inventory = inventory_population(population, binding, str(root / "inventory"), None)
    tasks, runtimes = panel_task_runtimes(inventory.qc_panel())
    if not all(runtime["task_machine"]["cpus"] == 1 for runtime in runtimes):
        raise ValueError("Allocation differs from the tested solver profile")
    (root / "sample-ids.json").write_text(json.dumps([{"task_id": t.id, **outcomes[t.id]} for t in tasks], indent=2))
    (root / "inventory.json").write_text(json.dumps([inventory.model_dump(mode="json")], indent=2))
    print(f"Verified {len(tasks)} sampled task IDs from {len(outcomes)} qualified PRs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_url")
    parser.add_argument("output")
    args = parser.parse_args()
    if any(p.startswith("s3://") for p in (args.input_url, args.output)):
        configure_coreweave_s3()
    build_inventory(args.input_url, args.output)
