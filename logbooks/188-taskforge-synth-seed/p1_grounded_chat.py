# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build factual and research authoring packets from qualified real evidence."""

import argparse

from p1_quality import normalized_words
from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import admit, render_proposals
from rigging.filesystem.storage_path import StoragePath

REQUESTS = {
    "simpleqa-verified": (
        "Ask one short, precisely scoped factual question about the supplied claim. Use the agreed source answer "
        "and check the underlying references. Conflicting dates, entities or definitions make the question unusable. "
        "Do not widen the answer set to reconcile conflicting sources. Grade only the requested fact."
    ),
    "frontierscience-research": (
        "Create a research reasoning problem from the supplied paper. Choose a claim that requires reasoning "
        "across its method, results and assumptions. Use a discipline-appropriate question such as comparing "
        "explanations, identifying a confound, interpreting divergent evidence or transferring a method. "
        "Keep rubric details private and allow the solver to use relevant scientific knowledge."
    ),
}


def records(rows, family):
    for row in rows:
        record = {**authoring_record(row), "evidence": row["text"]}
        if family == "simpleqa-verified":
            statements = row["corroborating_sources"]
            values = {normalized_words(item["answer"]) for item in statements}
            if len({item["url"] for item in statements}) < 2 or len(values) != 1 or not next(iter(values), ()):
                continue
            record.update(answer=statements[0]["answer"], corroborating_sources=statements)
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
