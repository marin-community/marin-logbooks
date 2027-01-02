# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build grounded families from qualified natural document records."""

import argparse
import json
from hashlib import sha256

from p1_document_registry import document_assignments, document_fingerprint
from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import admit, render_proposals
from rigging.filesystem.storage_path import StoragePath
from taskforge.stages.quality import AUTHOR_SCAFFOLD, EVAL_CUES, EVAL_LABELS, LEAK_CUES

DOCUMENT_INSTRUCTIONS = {
    "facts-grounding-v2": (
        "Write a natural request of the designated request type in the evidence packet. Ground the reply in "
        "the supplied document. Put the relevant support in a substantive JudgeSpec rubric. Require a direct "
        "response to the request. A source dump or unsupported claim must earn zero. A correct claim with a "
        "warranted hedge earns credit."
    ),
    "longbench-v2": (
        "Write one four-choice, context-grounded question in the designated context stratum in the evidence "
        "packet. Keep the whole selected context. Require inference across distant parts of that context, such "
        "as examples, turns, files or source records. Anchor the question to two specific labels, events or "
        "records from the supplied document. Derive a separate observation from each. Construct the four options "
        "by crossing two plausible values for the first observation with two for the second, so knowing either "
        "observation alone leaves two options. The private reference must point to both supporting passages and "
        "show how their combination selects the key. Choose facts that can vary across otherwise similar documents. "
        "Avoid questions about standard definitions or recommended practices that can be answered from general "
        "knowledge. Express every option independently of the source's wording."
    ),
}
REQUEST_TYPES = {
    "facts-grounding-v2": frozenset(
        {
            "fact finding",
            "find and summarize",
            "effect analysis",
            "explanation",
            "comparison",
            "pros and cons",
            "summarize and format",
            "summarize",
            "rewrite",
        }
    ),
    "longbench-v2": frozenset(
        {
            "single-document QA",
            "multi-document QA",
            "in-context learning",
            "dialogue history",
            "code repository",
            "structured data",
        }
    ),
}


def document_has_visible_cue(text: str) -> bool:
    """Detect an unchanged source that would fail the solver-visible cue checks."""
    return any(pattern.search(text) for pattern in (EVAL_CUES, EVAL_LABELS, AUTHOR_SCAFFOLD, LEAK_CUES))


def document_records(rows: list[dict], family: str):
    """Retain document-level evidence for authoring and exact source decontamination."""
    for row in rows:
        if row.get("task_type") not in REQUEST_TYPES[family]:
            raise ValueError(f"Seed {row['seed_id']} has no benchmark request type for {family}")
        yield {
            **authoring_record(row),
            "document": row["text"],
            "document_sha256": document_fingerprint(row["text"]).digest,
            "document_domain": row.get("document_domain", row.get("source", "")),
            "document_license_text": row.get("license_text"),
            "document_tokens": row["token_count"],
            "task_type": row["task_type"],
        }


def screened_documents(rows: list[dict], seal: StoragePath) -> tuple[frozenset[str], str]:
    """Reuse an exact excerpt's completed holdout screen for writer admission."""
    raw = seal.read_bytes()
    report = json.loads(raw)
    if not report["source_sha256"] or not report["l1_receipt"] or not report["l2_receipt"]:
        raise ValueError("Document writer reuse requires a sealed L1 and L2 report")
    screened = {row["excerpt_sha256"]: row for row in report["rows"]}
    if len(screened) != len(report["rows"]):
        raise ValueError("Duplicate content in the sealed excerpt report")
    eligible = set()
    for row in rows:
        excerpt = screened.get(row["text_sha256"])
        if excerpt is None:
            raise ValueError("A selected document does not match a screened excerpt")
        if not excerpt["l1_flag"] and excerpt["l2_verdict"] == "INDEPENDENT":
            eligible.add(row["seed_id"])
    return frozenset(eligible), sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=tuple(DOCUMENT_INSTRUCTIONS))
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    parser.add_argument("--other-family-manifest", type=StoragePath)
    parser.add_argument("--output", type=StoragePath, default=REPAIR_OUTPUT)
    parser.add_argument("--sealed-source-screen", type=StoragePath)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    rows = qualified_seed_rows(args.seed_manifest, args.family)
    if args.other_family_manifest is not None:
        other_family = next(family for family in DOCUMENT_INSTRUCTIONS if family != args.family)
        pools = {args.family: rows, other_family: qualified_seed_rows(args.other_family_manifest, other_family)}
        rows = document_assignments(pools).get(args.family, [])
    if args.family == "longbench-v2" and any(row["token_count"] < 32_768 for row in rows):
        raise ValueError("Each LongBench document must cover at least 32,768 source tokens")
    screened = None
    if args.sealed_source_screen is not None:
        screened, checksum = screened_documents(rows, args.sealed_source_screen)
        (args.output / args.family / "screening-reuse.json").write_text(
            json.dumps(
                {
                    "screen": str(args.sealed_source_screen),
                    "sha256": checksum,
                    "matched": len(rows),
                    "eligible": len(screened),
                },
                sort_keys=True,
            )
        )
        print("P1_SPECIALIZED_REUSED_SOURCE_SCREEN", args.family, len(rows), len(screened), checksum, flush=True)
    if args.render_only:
        render_proposals(
            args.family, document_records(rows, args.family), DOCUMENT_INSTRUCTIONS[args.family], output=args.output
        )
        return
    admit(
        args.family,
        document_records(rows, args.family),
        DOCUMENT_INSTRUCTIONS[args.family],
        output=args.output,
        screened=screened,
    )


if __name__ == "__main__":
    main()
