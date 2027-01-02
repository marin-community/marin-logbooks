# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize VerifyIt tasks from fixed, qualified reference intervals."""

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from hashlib import sha256
from itertools import zip_longest
from random import Random

from genomeqa_briefs import records
from p1_1405_author_publish import publish_screened_direct
from p1_1405_writer_reserves import used_sources
from p1_decon import read
from p1_direct_materialization import DirectInput, abandoned_slots, run_materialization
from p1_quality import balanced_choices
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_status import effective_slots
from p1_seeds import qualified_seed_rows
from p1_specialized import TEMPLATE_CAP, render_proposals, seal_proposals
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource
from taskforge.model.controls import Candidate, Control, ControlKind, RewardBand
from taskforge.stages.quality import CANONICAL_REPLY
from verifyit.spec import ExactSpec

FAMILY = "genomeqa"
OPERATIONS = frozenset({"coordinate-conversion", "annotation-ordering", "interval-comparison"})


def balanced_intervals(qualified: Iterable[dict], limit: int) -> list[dict]:
    """Draw unused annotation records across the three supported operations."""
    if limit <= 0:
        return []
    groups = {operation: [] for operation in sorted(OPERATIONS)}
    for row in qualified:
        operation = row["operation"]
        if operation in groups:
            groups[operation].append(row)
    selected = []
    templates = Counter()
    for group in zip_longest(*groups.values()):
        for row in group:
            if row is None:
                continue
            template = row.get("template_key")
            if template and templates[template] == TEMPLATE_CAP:
                continue
            templates[template] += 1
            selected.append(row)
            if len(selected) == limit:
                return selected
    return selected


def interval_question(
    operation: str, intervals: Sequence[Sequence[int]]
) -> tuple[str, str, tuple[str, ...], str] | None:
    """Return a source-local problem with a mechanically derived answer."""
    (a, b), (c, d) = intervals
    if operation == "coordinate-conversion":
        return (
            "What are the equivalent zero-based, half-open intervals for features X and Y, in that order?",
            f"[{a - 1}, {b}) and [{c - 1}, {d})",
            (
                f"[{a}, {b}) and [{c}, {d})",
                f"[{a - 1}, {b - 1}) and [{c - 1}, {d - 1})",
                f"[{a}, {b + 1}) and [{c}, {d + 1})",
            ),
            "Subtract one from each start. Each inclusive end becomes the exclusive boundary.",
        )
    if operation == "annotation-ordering":
        starts = ("X starts first", "Both start together", "Y starts first")
        ends = ("X ends first", "both end together", "Y ends first")
        first = (a > c) - (a < c) + 1
        last = (b > d) - (b < d) + 1
        other_first = (first + 1) % len(starts)
        other_last = (last + 1) % len(ends)
        return (
            "In increasing reference coordinate order, how do the start coordinates and end coordinates compare?",
            f"{starts[first]}, and {ends[last]}.",
            (
                f"{starts[other_first]}, and {ends[last]}.",
                f"{starts[first]}, and {ends[other_last]}.",
                f"{starts[other_first]}, and {ends[other_last]}.",
            ),
            "Compare the two starts and the two ends independently.",
        )
    if operation == "interval-comparison":
        left, right = b - a + 1, d - c + 1
        worked = f"Subtract each start from its end and add one: {b} - {a} + 1 and {d} - {c} + 1."
        stem = "Compare the inclusive lengths. If one feature is longer, give the difference."
        if left == right:
            return (
                stem,
                f"Both features span {left} bases.",
                ("X spans 1 more base.", "Y spans 1 more base.", f"Both features span {left + 1} bases."),
                worked,
            )
        longer, shorter = ("X", "Y") if left > right else ("Y", "X")
        difference = abs(left - right)
        return (
            stem,
            f"{longer} spans {difference} more bases.",
            (
                f"{shorter} spans {difference} more bases.",
                f"{longer} spans {difference + 1} more bases.",
                f"{shorter} spans {difference + 1} more bases.",
            ),
            worked,
        )
    return None


def verified_interval_task(seed: dict, identity: str) -> tuple[TaskSpec, tuple[Control, ...]]:
    """Grade the whole option letter and retain the reference derivation privately."""
    intervals = seed["annotated_intervals"]
    operation = seed["operation"]
    question = interval_question(operation, intervals)
    if question is None:
        raise ValueError("Need a supported and unambiguous annotation operation")
    stem, expected, alternatives, worked = question
    (a, b), (c, d) = intervals
    choice_text, key = balanced_choices(
        expected, alternatives, excerpt="", rng=Random(identity), key_index=ord(seed["mc_key_position"]) - ord("A")
    )
    choices = "\n".join(f"{letter}. {option}" for letter, option in zip("ABCD", choice_text, strict=True))
    prompt = (
        "Two feature annotations on the same reference use 1-based inclusive coordinates. "
        f"Feature X is [{a}, {b}], and feature Y is [{c}, {d}].\n\n"
        f"{stem}\n\n{choices}\n\nGive only the option letter."
    )
    wrong = "B" if key == "A" else "A"
    task = TaskSpec(
        id=f"genomeqa-interval-{identity}",
        source=Source(
            dataset="taskforge-188/genomeqa-qualified",
            revision=seed["source_revision"],
            row=seed["seed_id"],
            importer_revision="reference-intervals-v2",
        ),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(ExactSpec(expected=(key,))).grader,
        resources=ResourceGroups(oracle=(
            inline_resource(CANONICAL_REPLY, key.encode()),
            inline_resource("solution/intervals.txt", f"{worked}\n{expected}".encode()),
        )),
        labels={"capability_category": operation},
    )
    return task, (
        Control(Candidate(key), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        Control(Candidate(wrong), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
        Control(Candidate(f"{wrong}\n{key}"), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
        Control(
            Candidate(f"{key}\nI retract this choice."), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("runtime")
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--wave", default="interval-canary-2120")
    parser.add_argument("--scale-from", help="Use a previously published interval canary")
    args = parser.parse_args()
    if any(not wave.replace("-", "").isalnum() for wave in (args.wave, args.scale_from or args.wave)):
        parser.error("Wave names use letters, digits and hyphens")
    pilot = args.root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Native GenomeQA requires the approved P1 launch packet")
    output = pilot / "direct-materialization/genomeqa" / args.wave
    if args.screen:
        publish_screened_direct(pilot, output, args.runtime, FAMILY)
        return
    previous = None
    if args.scale_from:
        previous = output.parent / args.scale_from / "final-digest-screen/receipt.json"
        if read(previous)["accepted"] == 0:
            raise ValueError("The interval scale requires a published canary acceptance")
    manifest = args.root / "p1/tf188-seeds/manifests/genomeqa/seeds.json"
    used = used_sources(args.root, FAMILY)
    eligible = records(row for row in qualified_seed_rows(manifest, FAMILY) if row["seed_id"] not in used)
    occupied = effective_slots(pilot / "chat")
    open_slots = [(key, status) for key, status in abandoned_slots(args.root, FAMILY) if status not in occupied]
    candidates = balanced_intervals(eligible, min(12 if previous else 3, len(open_slots)))
    if not candidates or (not previous and {row["operation"] for row in candidates} != OPERATIONS):
        raise ValueError("The interval wave needs qualified rows and open slots")
    writer = output / "writer"
    inventory = writer / FAMILY / "sample.json"
    if not inventory.exists():
        rendered, seeds = render_proposals(
            FAMILY, candidates, "Use only the fixed reference annotation intervals.", output=writer,
        )
        seal_proposals(FAMILY, inventory.parent, rendered, seeds, set(), primary_count=len(candidates))
    by_seed = {row["seed_id"]: row for row in candidates}
    inputs = []
    for entry, (key, original) in zip(read(inventory)["sample"], open_slots[: len(candidates)], strict=True):
        proposal = entry["proposal"]
        evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        payload = evidence.read_bytes()
        seed = json.loads(payload)
        if seed["seed_qualification"] != by_seed[seed["seed_id"]]["seed_qualification"]:
            raise ValueError("The proposal does not match its qualified source")
        checksum = sha256(payload).hexdigest()
        task, controls = verified_interval_task(seed, checksum[:24])
        inputs.append(DirectInput(
            key, original, proposal, original, str(evidence), checksum, seed["operation"], task, controls,
        ))
    run_materialization(
        args.root, output, args.runtime, FAMILY, spare_slots=min(4, len(inputs)),
        canary_receipt=previous, refill_inputs=tuple(inputs),
    )


if __name__ == "__main__":
    main()
