# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and validate PDBThink tasks with one pinned source for the question and answer."""

import argparse
from collections import Counter
from hashlib import sha256

from p1_decon import read, write
from p1_driver import validate_prebuilt_inputs
from p1_quality import PDBTHINK_STRUCTURE_IMPORTER
from p1_review_refresh import checked_structure_evidence
from p1_seed_l1 import seal_from_source_screens
from p1_specialized import REFERENCES, TARGET, render_proposals
from pdbthink_briefs import STRUCTURE_FILENAME, model_contacts, queries, structure_models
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
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX
from taskforge.lowering import requirements
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand
from taskforge.stages.quality import CANONICAL_REPLY
from verifyit.spec import ExactSpec

FAMILY = "pdbthink"
STRUCTURE_RESOURCE = f"workspace/{STRUCTURE_FILENAME}"
ANSWER_CAP_FRACTION = 0.16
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
        "Consider only PHE, TYR and TRP. Compare the models in their order in the file."
    ),
}


def verified_record(source: dict, cif: str, answer_counts: Counter, cap: int) -> dict | None:
    if sha256(cif.encode()).hexdigest() != source["structure_sha256"]:
        raise ValueError("The qualified structure changed before task rendering")
    models = structure_models(cif)
    category = source["capability_category"]
    identities = sorted(set.intersection(*(set(model) for model in models)))
    contact_sets = model_contacts(models, category, source["cutoff_angstroms"], identities)
    variants = queries(models, category, contact_sets)
    eligible = [variant for variant in variants if answer_counts[variant.answer] < cap]
    if not eligible:
        return None
    variant = min(eligible, key=lambda choice: (answer_counts[choice.answer], choice.answer < 2, choice.name))
    answer_counts[variant.answer] += 1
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
        "Use the standard residues in the full selected chains, excluding insertion-coded residues. "
        "Treat two eligible residues as in contact when their C\N{GREEK SMALL LETTER ALPHA} "
        f"distance is at most {cutoff:g} Å. "
        f"{CONTACT_RULES[category]}"
    )
    prompt = f"{contact_definition}\n\n{source['query']} Reply with only the integer in digits, without units or prose."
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
        grader=verifyit_package(ExactSpec((expected,), ignore_whitespace=False)).grader,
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
        Control(Candidate(f"The answer is {expected}."), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
        Control(Candidate(f"{expected}.0"), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
    )
    checked_structure_evidence(task, source)
    return task, controls


def stage(qualified: StoragePath, output: StoragePath, screens: list, count: int) -> None:
    selection = read(qualified / "sample.json")
    records, answer_counts = [], Counter()
    cap = max(2, int(count * ANSWER_CAP_FRACTION))
    for row in (*selection["sample"], *selection["reserve"]):
        resource = StoragePath(row["proposal"].removesuffix(".proposal.json") + ".resources") / "seed"
        source = read(resource / "evidence.json")
        record = verified_record(source, (resource / STRUCTURE_FILENAME).read_text(), answer_counts, cap)
        if record is not None:
            records.append(record)
    print("P1_PDBTHINK_SOURCE_ANSWER_SPREAD", dict(answer_counts), flush=True)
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
    categories = Counter(record["capability_category"] for record in records)
    print("P1_PDBTHINK_VERIFIED_PLAN", len(inputs), dict(categories), flush=True)


def validate(
    root: StoragePath,
    output: StoragePath,
    wave: str,
    resume_held: bool,
    shared_teacher_routes: tuple[str, str] | None = None,
) -> None:
    inputs = read(output / "input-plan.json")
    accepted, outcomes = validate_prebuilt_inputs(
        root, output, wave, FAMILY, inputs, resume_held=resume_held, shared_teacher_routes=shared_teacher_routes
    )
    entries = []
    for entry, task in accepted:
        evidence = StoragePath(entry["proposal"].removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        checked_structure_evidence(task, read(evidence))
        entries.append(entry)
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
    parser.add_argument("--shared-teacher-routes", nargs=2, metavar=("DEEPSEEK", "MISTRAL"))
    args = parser.parse_args()
    if args.operation == "stage":
        if args.qualified is None or not args.reuse_screen:
            parser.error("Staging requires the qualified sample and its reference screens")
        stage(args.qualified, args.output, [tuple(screen) for screen in args.reuse_screen], args.count)
    else:
        if args.root is None or args.wave is None:
            parser.error("Validation requires a root and wave")
        routes = args.shared_teacher_routes
        if routes and any(not route.startswith("/serve/teacher-") for route in routes):
            parser.error("Shared teachers must be registered Iris serving aliases")
        route_pair = (routes[0], routes[1]) if routes else None
        validate(args.root, args.output, args.wave, args.resume_held, route_pair)


if __name__ == "__main__":
    main()
