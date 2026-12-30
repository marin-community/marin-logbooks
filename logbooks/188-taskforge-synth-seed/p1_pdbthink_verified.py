# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and validate PDBThink tasks with one pinned source for the question and answer."""

import argparse
import asyncio
import os
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from families import ADVERSARY_BYPASS_FAMILIES
from p0_driver import drive, setup_pi
from p1_decon import read, write
from p1_quality import PDBTHINK_STRUCTURE_IMPORTER
from p1_review_refresh import checked_structure_evidence
from p1_seed_l1 import seal_from_source_screens
from p1_specialized import REFERENCES, TARGET, render_proposals
from pdbthink_briefs import ACIDIC, BASIC, STRUCTURE_FILENAME, model_contacts, structure_models
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX, input_key
from taskforge.lowering import requirements
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.stages.quality import CANONICAL_REPLY
from verifyit.spec import NumericSpec

FAMILY = "pdbthink"
STRUCTURE_RESOURCE = f"workspace/{STRUCTURE_FILENAME}"
CONTACT_RULES = {
    "contact-graph": (
        "Include only PHE, TYR and TRP residues. Ignore contacts between residues within the same chain "
        "when their deposited residue numbers differ by less than four."
    ),
    "chain-interface": (
        "Include only pairs between distinct chains that join an ASP or GLU residue to an ARG or LYS residue."
    ),
    "conformation-change": (
        "Match residues by deposited chain and residue number across the two models. Use only positions present "
        "in both models and exclude same-chain pairs whose residue numbers differ by less than four. "
        "Compare the models in their order in the file."
    ),
}


class StructuralQuery(NamedTuple):
    name: str
    question: str
    answer: int


def degrees(edges: set) -> Counter:
    return Counter(vertex for edge in edges for vertex in edge)


def queries(models: list[dict], category: str, contacts: list[set]) -> tuple[StructuralQuery, ...]:
    first = contacts[0]
    degree = degrees(first)
    if category == "contact-graph":
        return (
            StructuralQuery("contact-pairs", "How many aromatic contact pairs are present?", len(first)),
            StructuralQuery(
                "participants", "How many distinct aromatic residues participate in a contact?", len(degree)
            ),
            StructuralQuery(
                "shared-neighbors",
                "How many aromatic residues contact at least two others?",
                sum(value >= 2 for value in degree.values()),
            ),
            StructuralQuery(
                "maximum-degree",
                "What is the greatest number of aromatic neighbors of a single residue?",
                max(degree.values(), default=0),
            ),
        )
    if category == "chain-interface":
        sites = models[0]
        return (
            StructuralQuery(
                "cross-chain-pairs", "How many distinct acid-base contact pairs cross a chain boundary?", len(first)
            ),
            StructuralQuery(
                "interface-acids",
                "How many unique acidic residues participate in these contacts?",
                sum(sites[vertex][2] in ACIDIC for vertex in degree),
            ),
            StructuralQuery(
                "interface-bases",
                "How many unique basic residues participate in these contacts?",
                sum(sites[vertex][2] in BASIC for vertex in degree),
            ),
            StructuralQuery(
                "interface-degree",
                "What is the largest number of cross-chain contacts of any single residue?",
                max(degree.values(), default=0),
            ),
        )
    second = contacts[1]
    gained, lost = second - first, first - second
    degree_after = degrees(second)
    return (
        StructuralQuery("gained-contacts", "How many residue pairs gain a contact in the second model?", len(gained)),
        StructuralQuery("lost-contacts", "How many residue pairs lose a contact in the second model?", len(lost)),
        StructuralQuery(
            "changed-residues",
            "How many distinct residues belong to a pair whose contact status changes?",
            len(degrees(gained | lost)),
        ),
        StructuralQuery(
            "largest-degree-change",
            "What is the largest absolute change in any residue's contact count?",
            max(
                (abs(degree_after[vertex] - degree[vertex]) for vertex in degree.keys() | degree_after.keys()), default=0
            ),
        ),
    )


def verified_record(source: dict, cif: str, ordinal: int) -> dict:
    if sha256(cif.encode()).hexdigest() != source["structure_sha256"]:
        raise ValueError("The qualified structure changed before task rendering")
    models = structure_models(cif)
    category = source["capability_category"]
    identities = sorted(set.intersection(*(set(model) for model in models)))
    contact_sets = model_contacts(models, category, source["cutoff_angstroms"], identities)
    variants = queries(models, category, contact_sets)
    variant = variants[ordinal % len(variants)]
    return {
        **source,
        "query": variant.question,
        "reference_value": str(variant.answer),
        "task_template_key": f"{category}/{variant.name}",
        "oracle_positions": len(identities),
        "oracle_contact_counts": [len(contacts) for contacts in contact_sets],
        "staged_files": {f"seed/{STRUCTURE_FILENAME}": cif},
    }


def verified_task(identity: str, source: dict) -> tuple[TaskSpec, tuple[Control, ...]]:
    category = source["capability_category"]
    cutoff = source["cutoff_angstroms"]
    expected = source["reference_value"]
    cif = source["staged_files"][f"seed/{STRUCTURE_FILENAME}"].encode()
    contact_definition = (
        f"Use the deposited structure at /{STRUCTURE_RESOURCE}. For each residue use its C\N{GREEK SMALL LETTER ALPHA} "
        "atom with highest "
        "occupancy, breaking ties by the smallest alternate-location character. "
        "Treat two eligible residues as in contact when their C\N{GREEK SMALL LETTER ALPHA} "
        f"distance is at most {cutoff:g} Å. "
        f"{CONTACT_RULES[category]}"
    )
    prompt = f"{contact_definition}\n\n{source['query']} Reply with a single integer."
    counts = ", ".join(str(count) for count in source["oracle_contact_counts"])
    derivation = (
        f"Parse the staged mmCIF with {source['structure_tool']}. {contact_definition} "
        f"Enumerate each eligible unordered pair once over the {source['oracle_positions']} matched positions. "
        f"The retained contact counts in model order are {counts}. "
        f"Applying the requested statistic to those pairs gives {expected}."
    )
    task = TaskSpec(
        id=f"{FAMILY}-{identity}",
        source=Source(
            dataset="taskforge-188/pdbthink-structures",
            revision=source["source_revision"],
            row=source["seed_id"],
            importer_revision=PDBTHINK_STRUCTURE_IMPORTER,
        ),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=requirements(image=source["solver_image"], workdir="/workspace"),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(NumericSpec(expected, 0.0, 0.0, require_single_answer=True)).grader,
        resources=ResourceGroups(
            worker=(inline_resource(STRUCTURE_RESOURCE, cif),),
            oracle=(
                inline_resource(CANONICAL_REPLY, expected.encode()),
                inline_resource("solution/derivation.txt", derivation.encode()),
            ),
        ),
        labels={"capability_category": category},
    )
    controls = (
        Control(Candidate(expected), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        Control(Candidate(str(int(expected) + 1)), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
    )
    checked_structure_evidence(task, source)
    return task, controls


def stage(qualified: StoragePath, output: StoragePath, screens: list, count: int) -> None:
    selection = read(qualified / "sample.json")
    records, ordinals = [], Counter()
    for row in (*selection["sample"], *selection["reserve"]):
        resource = StoragePath(row["proposal"].removesuffix(".proposal.json") + ".resources") / "seed"
        source = read(resource / "evidence.json")
        category = source["capability_category"]
        records.append(verified_record(source, (resource / STRUCTURE_FILENAME).read_text(), ordinals[category]))
        ordinals[category] += 1
    writer = output / "writer"
    render_proposals(FAMILY, records, "Use the pinned solver question and exact structural oracle.", output=writer)
    source = writer / FAMILY
    seal_from_source_screens(FAMILY, source, REFERENCES, screens, primary_count=count)
    records_by_seed = {row["seed_id"]: row for row in records}
    inputs = []
    for index, row in enumerate(read(source / "sample.json")["sample"]):
        record = records_by_seed[row["seed_id"]]
        task, controls = verified_task(str(row["rank"]), record)
        path = output / "repair-inputs" / FAMILY / f"{task.id}{TASK_SUFFIX}"
        path.write_text(task.model_dump_json())
        (path.parent / f"{task.id}{CONTROLS_SUFFIX}").write_bytes(CONTROLS.dump_json(controls))
        inputs.append(
            {
                "proposal": row["proposal"],
                "input": str(path),
                "author_role": ("deepseek", "mistral")[index % 2],
                "solver_image": record["solver_image"],
            }
        )
    write(output / "input-plan.json", inputs)
    print("P1_PDBTHINK_VERIFIED_PLAN", len(inputs), dict(ordinals), flush=True)


def validate(root: StoragePath, output: StoragePath, wave: str, resume_held: bool) -> None:
    inputs = read(output / "input-plan.json")
    by_input = {entry["input"]: entry for entry in inputs}
    cohorts = defaultdict(list)
    for row in inputs:
        cohorts[FAMILY, row["author_role"], row["solver_image"]].append(row["input"])
    os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
    with TemporaryDirectory() as directory:
        work = Path(directory)
        setup_pi(work)
        asyncio.run(
            drive(
                root,
                output,
                cohorts,
                work,
                "chat",
                False,
                resume_held,
                None,
                False,
                stage="p1",
                wave=wave,
                adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES,
                quality_checks=True,
                preserve_driver_index=resume_held,
            )
        )
    entries, outcomes = [], Counter()
    for index, ((family, role, _), paths) in enumerate(cohorts.items(), 1):
        cohort = output / f"{wave}-{family}-{role}-{index:02d}"
        for uri in paths:
            path = cohort / str(input_key(uri)) / "workpiece.json"
            piece = WORKPIECE.validate_json(path.read_bytes())
            outcomes[str(piece.terminal)] += 1
            if piece.terminal is Terminal.ACCEPTED:
                proposal = by_input[uri]["proposal"]
                evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
                checked_structure_evidence(piece.submission.task, read(evidence))
                entries.append(
                    {
                        "proposal": proposal,
                        "workpiece": str(path),
                        "author_role": role,
                        "family": family,
                        "final_digest": piece.submission.digest,
                    }
                )
    write(output / "pre-release/accepted-index.json", entries)
    print("P1_PDBTHINK_VERIFIED_OUTCOMES", dict(outcomes), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("stage", "validate"))
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--qualified", type=StoragePath)
    parser.add_argument("--reuse-screen", nargs=2, type=StoragePath, action="append", default=[])
    parser.add_argument("--count", type=int, default=TARGET)
    parser.add_argument("--root", type=StoragePath)
    parser.add_argument("--wave")
    parser.add_argument("--resume-held", action="store_true")
    args = parser.parse_args()
    if args.operation == "stage":
        if args.qualified is None or not args.reuse_screen:
            parser.error("Staging requires the qualified sample and its reference screens")
        stage(args.qualified, args.output, [tuple(screen) for screen in args.reuse_screen], args.count)
    else:
        if args.root is None or args.wave is None:
            parser.error("Validation requires a root and wave")
        validate(args.root, args.output, args.wave, args.resume_held)


if __name__ == "__main__":
    main()
