# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Render the writer-check sample from Available Atlas task metadata."""

import argparse
import itertools
import json
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from allowlist import Source, pinned_image, prompt_text, task_rows
from families import FAMILIES, REBENCH, REPAIR_SOURCES, TERMINAL_HORIZON, FamilySpec
from repair_inputs import original_allowed
from rigging.filesystem.storage_path import StoragePath
from taskforge.model.content_hash import digest
from taskforge.model.proposal import (
    BuildItem,
    Environment,
    Grounding,
    ProposalHeader,
    ResearchNeed,
    SourceKind,
    SourceRef,
    TaskProposal,
    Verification,
    parse,
    render,
)

SAMPLE_PER_FAMILY = 20
FULL_TASK_PROJECTIONS = frozenset({TERMINAL_HORIZON, REBENCH})
REPAIRS_PER_SOURCE = 5


def eligible_tasks(sources: tuple[str, ...], catalog: dict[str, Source]) -> Iterator[tuple[Source, dict]]:
    """Yield round-robin samples from the family's pinned Available inputs."""

    def read(source: Source) -> Iterator[tuple[Source, dict]]:
        if not source.trainable or not source.final_tasks_uri.startswith("s3://marin-us-east-02a/"):
            raise ValueError(f"Ineligible or out-of-region source {source.id}")
        if not source.final_tasks_sha256:
            print("W0_SOURCE_SKIPPED", source.id, "missing Atlas snapshot hash", flush=True)
            return
        for task in task_rows(
            source.final_tasks_uri, full_task=source.id in FULL_TASK_PROJECTIONS, sealed_rebench=source.id == REBENCH
        ):
            if task.get("id"):
                yield source, task

    # A bounded buffer is enough for this no-inference writer check.
    groups = []
    for source_id in sources:
        print("W0_SOURCE", source_id, flush=True)
        preview = list(itertools.islice(read(catalog[source_id]), 48))
        preview.sort(key=lambda item: pinned_image(item[1]) is None)
        groups.append(preview)
    interleaved = [item for batch in itertools.zip_longest(*groups) for item in batch if item is not None]
    yield from sorted(interleaved, key=lambda item: pinned_image(item[1]) is None)


def env_record(source: Source, task: dict, scenario: str, knobs: dict[str, str]) -> dict:
    labels = task.get("labels") or {}
    origin = task.get("source") or {}
    atlas = task.get("_atlas") or {}
    grader = task.get("grader") or atlas.get("grader") or {}
    metadata = atlas.get("metadata") or {}
    native = atlas.get("native") or {}
    return {
        "source_id": source.id,
        "source_revision": source.dataset_revision or origin.get("revision"),
        "snapshot_sha256": source.final_tasks_sha256,
        "task_id": task["id"],
        "docker_image": pinned_image(task),
        "pinned_build_bases": native.get("pinned_build_bases", ()),
        "repository": (
            native.get("repository")
            or labels.get("repository")
            or labels.get("repo")
            or origin.get("repo")
            or metadata.get("repo")
        ),
        "commit": (
            native.get("commit")
            or labels.get("base_commit")
            or labels.get("commit")
            or origin.get("commit")
            or metadata.get("base_commit")
            or metadata.get("commit")
        ),
        "test_command": (
            native.get("test_command")
            or grader.get("argv")
            or labels.get("test_command")
            or metadata.get("test_command")
        ),
        "taxonomy_leaf": scenario,
        "knobs": knobs,
    }


def proposal(family: FamilySpec, slot: int, seed: dict, *, repair: bool) -> TaskProposal:
    mode = "repair" if repair else "synth"
    resources = ("seed/env.json", "seed/original.json") if repair else ("seed/env.json",)
    action = (
        "Preserve the original intent and environment. Repair its grader and controls using the source artifact."
        if repair
        else "Write an independent task matching the capability and workflow. Use the seed for environment only."
    )
    build = (
        BuildItem("setup", "Prepare deterministic task data and workspace."),
        BuildItem("oracle", "Supply the reference solution and execute it to establish a positive control."),
        BuildItem("tests", "Supply hidden checks and negative and malformed controls."),
    )
    headings = {
        "Task": f"{action}\nCapability: {seed['taxonomy_leaf']}. Difficulty cell: {json.dumps(seed['knobs'])}.",
        "Realism and workflow": f"{family.workflow} Run offline in the pinned image from /seed/env.json.",
        "Research plan": "None. All supplied material is under /seed/.",
        "Build plan": family.build,
        "Grader design and controls": (
            f"{family.grader} Validate all controls and defer defect and decontamination decisions "
            "to the validation pipeline."
        ),
        "Risks and null conditions": family.null,
    }
    return TaskProposal(
        ProposalHeader(
            id=f"{family.name}/{mode}/{slot:03d}",
            source=SourceRef(SourceKind.CAPABILITY, f"{mode}:{seed['source_id']}/{seed['task_id']}", digest(seed)),
            environment=Environment.CONTAINER,
            verification=Verification.CODE,
            composite=(),
            grounding=Grounding.UNVERIFIED,
            research_need=ResearchNeed.NOT_NEEDED,
            research_reason="The source environment and files are supplied in /seed/.",
            research=(),
            build=build,
            resources=resources,
            null_reason=None if seed["docker_image"] else "Available source row has no verified image pin.",
        ),
        "\n\n".join(f"## {heading}\n\n{value}" for heading, value in headings.items()),
    )


def write_sample(catalog_path: Path, output: str, random_seed: int) -> dict:
    sources = (Source(**row) for row in json.loads(catalog_path.read_text()))
    catalog = {source.id: source for source in sources}
    taxonomy = json.loads((Path(__file__).parent / "taxonomies" / "agentic.json").read_text())
    report = Counter()
    sample = []
    seed_texts = []
    image_sets: dict[str, set[str]] = {}
    randomizer = random.Random(random_seed)
    root = StoragePath(output)
    if (root / "w0.json").exists():
        raise ValueError("The writer check output is sealed. Choose a new output prefix.")

    def write(family: FamilySpec, rows: Iterator[tuple[Source, dict]], count: int, *, repair: bool) -> None:
        key = "repair" if repair else family.name
        leaves = taxonomy[family.name]
        keys, values = zip(*family.knobs, strict=True)
        cells = list(itertools.product(leaves, *values))
        randomizer.shuffle(cells)
        candidates = itertools.islice(rows, count)
        produced = 0
        for slot, ((source, task), (leaf, *cell)) in enumerate(zip(candidates, cells, strict=False), 1):
            seed = env_record(source, task, leaf, dict(zip(keys, cell, strict=True)))
            document = render(proposal(family, slot, seed, repair=repair))
            parsed = parse(document)
            directory = root / ("repair" if repair else "synth") / family.name
            name = f"slot-{'repair-' if repair else ''}{slot:03d}"
            path = directory / f"{name}.proposal.json"
            sidecar = directory / f"{name}.resources" / "seed"
            (sidecar / "env.json").write_text(json.dumps(seed, sort_keys=True))
            if repair:
                original = {k: v for k, v in task.items() if k not in ("_atlas", "resources")}
                if not original.get("context"):
                    original["prompt"] = prompt_text(task)
                (sidecar / "original.json").write_text(json.dumps(original, sort_keys=True))
            path.write_text(document)
            produced += 1
            report[f"{key}/parsed"] += 1
            if family.needs_repository and not all(seed[field] for field in ("repository", "commit", "test_command")):
                report[f"{key}/missing_swe_metadata"] += 1
            if seed["docker_image"] is None:
                report[f"{key}/missing_image_pin"] += 1
            else:
                image_sets.setdefault(family.name, set()).add(seed["docker_image"])
            sample.append({"rank": len(sample) + 1, "proposal": str(path)})
            seed_texts.append(
                {
                    "id": parsed.header.id,
                    "family": family.name,
                    "repair": repair,
                    "source_id": source.id,
                    "task_id": seed["task_id"],
                    "repository": seed["repository"],
                    "text": prompt_text(task),
                }
            )
        report[f"{key}/shortfall"] += count - produced

    for family in FAMILIES:
        write(family, eligible_tasks(family.sources, catalog), SAMPLE_PER_FAMILY, repair=False)
        if source_id := REPAIR_SOURCES.get(family.name):
            candidates = (
                (source, task)
                for source, task in eligible_tasks((source_id,), catalog)
                if original_allowed(source, task)
            )
            write(family, candidates, REPAIRS_PER_SOURCE, repair=True)
    (root / "sample.json").write_text(json.dumps({"sample": sample}))
    (root / "seed-screen-input.json").write_text(json.dumps(seed_texts))
    result = {
        "counts": dict(sorted(report.items())),
        "image_counts": {key: len(images) for key, images in image_sets.items()},
    }
    (root / "w0.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=188)
    args = parser.parse_args()
    print("WRITER_CHECK", json.dumps(write_sample(args.catalog, args.output, args.seed), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
