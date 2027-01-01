# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Render repairs from reviewed source records in the benchmark's own strata."""

import argparse
import json
from hashlib import sha256

from p1_factual_sources import vetted_fact
from p1_seed_tiers import source_tier
from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import admit, render_proposals
from rigging.filesystem.storage_path import StoragePath
from taskforge.stages.quality_contract import IFBENCH_NAMESPACES
from verifyit.modes.ifeval import CONSTRAINTS, WORD_COUNT_DEFINITION

AUTHOR_REQUESTS = {
    "simpleqa-verified": (
        "Ask for precisely the one sourced relation and answer recorded in the seed. Preserve identifying "
        "qualifiers that disambiguate the subject and event. Ask about the world, without database pointers, "
        "tables, puzzles, identifiers or multi-field answers. Check every candidate and alias. "
        "Do not include the answer, any alias, or its disambiguated base label in the question."
    ),
    "imo-answerbench": (
        "Use the attached competition problem as seed evidence for the skill only. Create an independent "
        "olympiad-level problem with distinct mathematical content and independently derive its exact answer. "
        "Use VerifyIt MathSpec for closed-form answers. Use a declared VerifyIt JudgeSpec only when MathSpec cannot "
        "express the answer. Do not use an authored script, keyword scoring or a network fallback. "
        "Avoid textbook results, named exercises and cosmetic changes to standard problems. "
        "Keep a worked derivation in the private oracle resources. If the solver is asked for a final expression "
        "only, keep the derivation separate from the canonical reply and use the exact reply for the positive check."
    ),
    "imo-proofbench": (
        "Use the attached proof problem to identify a proof technique and level. Construct an independent "
        "claim and prove it yourself. State exactly that claim in the solver prompt and ask for its proof. Do not "
        "show the seed problem, transfer the authoring request to the solver, reveal the key technique, or ask "
        "for a textbook result or a cosmetic variant. Supply the JudgeSpec question, complete reference proof "
        "and any item-specific criteria. The pipeline supplies the common rubric."
    ),
    "multichallenge": (
        "Use the attached real dialogue to identify a recurring decision or constraint. Build a fresh "
        "multi-turn exchange with competing requirements and a later revision or follow-up. The final "
        "turn must not restate the earlier rules. The earlier assistant turns may confirm constraints, but "
        "must never contain the requested final deliverable or an earlier copy of the reference. Before "
        "submitting, replay the single complete reference and a reply that omits one retained requirement."
    ),
    "ifbench": (
        "Use the attached source procedure for a realistic deliverable combining several interacting "
        "constraints. Include a registered VerifyIt constraint in the assigned IFBench namespace recorded in "
        "the private seed. Choose an exact name from the seed's registered_constraints list and set the "
        "task label capability_category to the assigned namespace. Ordinary length, punctuation and keyword "
        "checks may supplement it. Require the "
        "specified outcome independently and test a failure that changes only the assigned constraint. "
        "When using length_constraints:number_words, omit a custom word definition or state the registered one: "
        f"{WORD_COUNT_DEFINITION}"
    ),
    "livecodebench": (
        "Use the attached real algorithmic task or upstream problem as seed evidence. Change the specification "
        "and relevant edge cases without copying the original prompt. Design stdin/stdout semantics and use a "
        "worked reference reply with varied cases that exercise the edge cases. Before submitting, run the "
        "reference directly as the requested program with each sample and each private case. Copy each "
        "complete sample input and output from those verified cases, including its terminal newline."
    ),
}


def records(rows, family, withdrawn=frozenset()):
    for index, row in enumerate(rows):
        record = {**authoring_record(row), "source_prompt": row["text"]}
        if family == "simpleqa-verified":
            fact = vetted_fact(row, withdrawn)
            if fact is None:
                continue
            record.update(fact)
        if family in {"imo-answerbench", "imo-proofbench"}:
            tier = source_tier(row["source"])
            if tier is None or tier != row["source_tier"]:
                raise ValueError("Math repair seed lacks an eligible, pinned source tier")
            record["source_tier"] = tier
        if family == "ifbench":
            capability = IFBENCH_NAMESPACES[index % len(IFBENCH_NAMESPACES)]
            registered = sorted(name for name in CONSTRAINTS if name.partition(":")[0] == capability)
            if not registered:
                raise ValueError(f"IFBench capability has no registered constraint: {capability}")
            record.update(
                capability_category=capability,
                constraint_namespace=capability,
                registered_constraints=registered,
            )
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=tuple(AUTHOR_REQUESTS))
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    parser.add_argument("--output", type=StoragePath, default=REPAIR_OUTPUT)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--source-uniqueness", type=StoragePath)
    parser.add_argument("--withdrawn-facts", type=StoragePath)
    args = parser.parse_args()
    rows = qualified_seed_rows(args.seed_manifest, args.family)
    withdrawn = set()
    if args.family == "simpleqa-verified":
        if args.source_uniqueness is None or args.withdrawn_facts is None:
            parser.error("SimpleQA requires measured uniqueness and the exact review withdrawals")
        withdrawn = {tuple(identity) for identity in json.loads(args.withdrawn_facts.read_bytes())["facts"]}
        receipt = json.loads(args.source_uniqueness.read_bytes())
        if receipt["manifest_sha256"] != sha256(args.seed_manifest.read_bytes()).hexdigest():
            raise ValueError("SimpleQA uniqueness receipt does not cover the qualified seed manifest")
        verified = receipt["verified"]
        rows = [{**row, **verified[row["seed_id"]]} for row in rows if row["seed_id"] in verified]
    writer = render_proposals if args.render_only else admit
    writer(
        args.family,
        records(rows, args.family, withdrawn),
        AUTHOR_REQUESTS[args.family],
        output=args.output,
    )


if __name__ == "__main__":
    main()
