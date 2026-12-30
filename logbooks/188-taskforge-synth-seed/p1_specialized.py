# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write and screen a P1 family from original or licensed source records."""

import json
from collections import Counter
from dataclasses import replace
from random import Random

from chat_proposals import chat_proposal
from decon_variants import retrieval, scan
from families import CHAT_FAMILIES
from p1_quality import AUTHORING_CHECKS, WITHIN_FAMILY_FAMILIES
from p1_seeds import ROOT
from rigging.filesystem.storage_path import StoragePath
from taskforge.model.content_hash import digest
from taskforge.model.proposal import Environment, Grounding, parse, render

REFERENCES = ROOT / "t6/writer-references-v1"
OUTPUT = ROOT / "p1/chat-specialized-v1"
TARGET = 50
TEMPLATE_CAP = 2
SOURCE_TEMPLATE_CAPS = {"simpleqa-verified": 3}
MC_OPTION_COUNTS = {
    "genomeqa": 4,
    "gpqa-diamond": 4,
    "longbench-v2": 4,
    "supergpqa-2500": 8,
}


def render_proposals(name, records, instruction, *, output: StoragePath) -> tuple[list[dict], list[dict]]:
    family = next(family for family in CHAT_FAMILIES if family.name == name)
    root = output / name
    if (root / "sample.json").exists():
        raise ValueError(f"Already screened {name}; choose a fresh output")
    samples, seeds = [], []
    rng = Random(1881432)
    positions = []
    for rank, record in enumerate(records, 401):
        staged_files = record.get("staged_files", {})
        image = record.get("solver_image")
        if name in MC_OPTION_COUNTS:
            size = MC_OPTION_COUNTS[name]
            if not positions:
                positions = list("ABCDEFGHIJ"[:size])
                rng.shuffle(positions)
            record = {**record, "mc_option_count": size, "mc_key_position": positions.pop()}
        original = chat_proposal(family, rank)
        header = replace(
            original.header,
            source=replace(original.header.source, ref=record["ref"], hash=digest(record)),
            grounding=Grounding.GROUNDED,
            environment=Environment.CONTAINER if image else original.header.environment,
            resources=("seed/evidence.json", *sorted(staged_files)),
            null_reason=None,
        )
        sections = (
            ("Task", instruction + " " + AUTHORING_CHECKS),
            (
                "Realism and workflow",
                family.workflow + " Ground the work in the attached seed without copying briefing phrases.",
            ),
            ("Research plan", "None. Read the checked source and reference in /seed/evidence.json."),
            ("Build plan", family.build + " Follow the source evidence and reproduce all reference checks."),
            ("Grader design and controls", family.grader + " Include positive, negative, and malformed controls."),
            ("Risks and null conditions", family.null + " Stop if evidence cannot support the verifier."),
        )
        proposal = replace(
            original, header=header, body="\n\n".join(f"## {title}\n\n{body}" for title, body in sections)
        )
        document = render(proposal)
        parse(document)
        stem = f"slot-{rank:03d}"
        path = root / f"{stem}.proposal.json"
        path.write_text(document)
        resource_root = root / f"{stem}.resources"
        (resource_root / "seed/evidence.json").write_text(
            json.dumps({key: value for key, value in record.items() if key != "staged_files"}, sort_keys=True)
        )
        for filename, contents in staged_files.items():
            (resource_root / filename).write_text(contents)
        sample = {"rank": rank, "proposal": str(path)}
        if image:
            sample["solver_image"] = image
        if "seed_qualification" in record:
            sample.update(seed_id=record["seed_id"], seed_qualification=record["seed_qualification"])
        if capability := record.get("capability_category"):
            sample["capability_category"] = capability
        if template := record.get("template_key"):
            sample["template_key"] = template
        if tier := record.get("source_tier"):
            sample["source_tier"] = tier
        samples.append(sample)
        seeds.append({"id": header.id, "family": name, "repair": False, "repository": None, "text": record["screen"]})
    (root / "seed-screen-input.json").write_text(json.dumps(seeds))
    print("P1_SPECIALIZED_RENDERED", name, len(seeds), flush=True)
    (root / "rendered-sample.json").write_text(json.dumps(samples))
    return samples, seeds


def seal_proposals(
    name: str, root: StoragePath, samples: list[dict], seeds: list[dict], flags: set[str], *, primary_count: int = TARGET
) -> None:
    if not 1 <= primary_count <= TARGET:
        raise ValueError(f"The primary cohort count must be between 1 and {TARGET}")
    selected = []
    templates = Counter()
    template_cap = SOURCE_TEMPLATE_CAPS.get(name, TEMPLATE_CAP)
    for row, seed in zip(samples, seeds, strict=True):
        template = row.get("template_key")
        if seed["id"] in flags or (template and templates[template] >= template_cap):
            continue
        selected.append(row)
        if template:
            templates[template] += 1
        if len(selected) == primary_count and name not in WITHIN_FAMILY_FAMILIES:
            break
    primary, reserve = selected[:primary_count], selected[primary_count:]
    print("P1_SPECIALIZED_ADMISSION", name, len(primary), "flags", len(flags), "reserve", len(reserve), flush=True)
    if len(primary) != primary_count:
        raise ValueError(f"{name} has {len(selected)} clean inputs; need {primary_count}")
    (root / "sample.json").write_text(
        json.dumps({
            "sample": primary,
            "reserve": reserve,
            "template_cap": template_cap,
            "template_counts": templates,
            "source_tier_counts": Counter(row["source_tier"] for row in primary if "source_tier" in row),
            "reserve_source_tier_counts": Counter(row["source_tier"] for row in reserve if "source_tier" in row),
        })
    )


def seal_screened_proposals(
    name: str, root: StoragePath, references: StoragePath, *, primary_count: int = TARGET
) -> None:
    """Seal an existing render using the merged L1 evidence for its exact inputs."""
    samples = json.loads((root / "rendered-sample.json").read_bytes())
    seeds = json.loads((root / "seed-screen-input.json").read_bytes())
    receipt = json.loads((root / "seed-decon-encoder-cpu.json").read_bytes())
    flags = set(receipt["flagged_seed_ids"])
    if receipt["families"][name]["submitted"] != len(seeds) or not flags <= {seed["id"] for seed in seeds}:
        raise ValueError(f"The merged {name} screen does not cover its rendered inputs")
    retrieval(str(root), str(references))
    seal_proposals(name, root, samples, seeds, flags, primary_count=primary_count)


def reuse_screen(previous: StoragePath, seeds: list[dict]) -> set[str]:
    """Reuse a writer scan only for exact tested texts from the same family."""
    prior = json.loads((previous / "seed-screen-input.json").read_text())
    receipt = json.loads((previous / "seed-decon-encoder-cpu.json").read_text())
    flagged = set(receipt["flagged_seed_ids"])
    if flagged - {row["id"] for row in prior} or sum(
        value["submitted"] for value in receipt["families"].values()
    ) != len(prior):
        raise ValueError("The prior writer screen does not cover its recorded inputs")
    screened = {(row["family"], row["text"]) for row in prior}
    blocked = {(row["family"], row["text"]) for row in prior if row["id"] in flagged}
    if any((row["family"], row["text"]) not in screened for row in seeds):
        raise ValueError("A replacement manifest changed the writer screen input")
    return {row["id"] for row in seeds if (row["family"], row["text"]) in blocked}


def admit(
    name,
    records,
    instruction,
    *,
    output: StoragePath = OUTPUT,
    refs: StoragePath = REFERENCES,
    screened: frozenset[str] | None = None,
    screened_writer: StoragePath | None = None,
) -> None:
    samples, seeds = render_proposals(name, records, instruction, output=output)
    root = output / name
    if screened_writer is not None:
        if screened is not None:
            raise ValueError("Choose one writer screening receipt")
        flags = reuse_screen(screened_writer, seeds)
        print("P1_SPECIALIZED_REUSED_WRITER_SCREEN", name, len(seeds), len(flags), flush=True)
    elif screened is None:
        flags = set(scan(str(root), str(refs), device="cpu")["flagged_seed_ids"])
        retrieval(str(root), str(refs))
    else:
        flags = {seed["id"] for row, seed in zip(samples, seeds, strict=True) if row["seed_id"] not in screened}
    seal_proposals(name, root, samples, seeds, flags)
