# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build factual and research authoring packets from qualified real evidence."""

import argparse
from collections import Counter
from hashlib import sha256

from p1_quality import normalized_words
from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import admit, render_proposals
from rigging.filesystem.storage_path import StoragePath

SIMPLEQA_PROPERTY_CAP = 8

REQUESTS = {
    "simpleqa-verified": (
        "Ask one short, precisely scoped factual question about the supplied claim. Use the agreed source answer "
        "and check the underlying references. Conflicting dates, entities or definitions make the question unusable. "
        "Ask about the underlying world fact in natural language. Keep the source database, property names, "
        "item identifiers, links and claim schema private. Do not repeat the given answer in the question. "
        "Supply only the question, corroborated reference and accepted aliases for the canonical JudgeSpec. "
        "Do not widen the answer set to reconcile conflicting sources."
    ),
    "frontierscience-research": (
        "Create a research reasoning problem from the supplied paper. Choose a claim that requires reasoning "
        "across its method, results and assumptions. Use a discipline-appropriate question such as comparing "
        "explanations, identifying a confound, interpreting divergent evidence or transferring a method. "
        "Include the excerpt, data or observations needed to answer in the visible task. "
        "Write each checklist criterion for a requested element or a claim that every complete correct reply entails. "
        "If the solver may choose evidence, accept any valid evidence and do not require a particular source example. "
        "Do not score unasked caveats, tangential implications or claims present only in the worked reference. "
        "In task.json resources.oracle, embed a second inline base64 file at solution/prompt-only.txt. "
        "Its UTF-8 text must answer every explicit request using only the solver-visible task and standard "
        "background knowledge. Keep the full worked reference in solution/answer.txt and in the positive "
        "control. Verify both oracle entries are embedded in task.json before submission. "
        "Keep rubric details private and allow the solver to use relevant scientific knowledge."
    ),
}


def records(rows, family):
    properties: Counter[str] = Counter()
    for row in rows:
        record = {**authoring_record(row), "evidence": row["text"]}
        if family == "simpleqa-verified":
            statements = row["corroborating_sources"]
            values = {normalized_words(item["answer"]) for item in statements}
            if len({item["url"] for item in statements}) < 2 or len(values) != 1 or not next(iter(values), ()):
                continue
            property_id = row["property"]
            if properties[property_id] >= SIMPLEQA_PROPERTY_CAP:
                continue
            properties[property_id] += 1
            fact = statements[0]["answer"]
            template = sha256(f"{property_id}:{' '.join(normalized_words(fact))}".encode()).hexdigest()
            record.update(
                answer=fact, corroborating_sources=statements, capability_category=row["category"], template_key=template
            )
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=tuple(REQUESTS))
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    parser.add_argument("--output", type=StoragePath, default=REPAIR_OUTPUT)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    writer = render_proposals if args.render_only else admit
    writer(
        args.family,
        records(qualified_seed_rows(args.seed_manifest, args.family), args.family),
        REQUESTS[args.family],
        output=args.output,
    )


if __name__ == "__main__":
    main()
