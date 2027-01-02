# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Screen licensed FACTS documents disjoint from the existing context allocations."""

import argparse
import asyncio
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import cycle, zip_longest
from urllib.parse import urlsplit

from decon_variants import retrieval
from p1_decon import (
    CONTROL_COUNT,
    L1_RECEIPT,
    assemble_l1,
    compare,
    l1_partition,
    l1_reference_counts,
    l1_shard_name,
    prepare_pairs,
    read,
    write,
)
from p1_document_registry import FACTS_SOURCE_HOSTS, LONG_CONTEXT_FAMILIES, document_assignments, facts_publisher
from p1_documents import REQUEST_TYPES
from p1_rno_resize import wait_for_writer
from p1_screened_status import effective_slots, slot_status_paths
from p1_seed_l1 import score_l1, source_screen_hashes
from p1_seeds import qualified_seed_rows, seed_license_allowed
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE
from taskforge.stages.quality import visible_text

FAMILY = "facts-grounding-v2"
ARCHIVES = ("r4-modern-documents-v3", "r4-modern-documents-v2", "r4-technical-documents")
FACTS_L1_SHARDS = 10


def stage_completed_sources(
    full: StoragePath, output: StoragePath, references: StoragePath, completed: tuple[int, ...]
) -> None:
    """Copy source and retrieval rows with complete, independently verified L1 partitions."""
    rows = read(full / "seed-screen-input.json")
    partitions = [
        (l1_partition(rows, index, FACTS_L1_SHARDS), read(full / l1_shard_name(index, FACTS_L1_SHARDS)))
        for index in completed
    ]
    selected = set().union(*(partition for partition, _ in partitions))
    if not selected:
        raise ValueError("No completed source partitions")
    write(output / L1_RECEIPT, assemble_l1(partitions, l1_reference_counts(references)))
    write(output / "seed-screen-input.json", [row for row in rows if row["id"] in selected])
    write(output / "selection.json", [row for row in read(full / "selection.json") if row["seed_id"] in selected])
    write(
        output / "seed-retrieval-tfidf.json",
        [row for row in read(full / "seed-retrieval-tfidf.json") if row["seed"] in selected],
    )
    print("P1_1405_FACTS_PARTIAL_L1", len(selected), len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("writer", nargs="?")
    parser.add_argument("--output", type=StoragePath)
    parser.add_argument(
        "--publisher-stage",
        type=StoragePath,
        action="append",
        default=[],
        help="Draw only from the supplied publisher intakes",
    )
    parser.add_argument("--prior-manifest", type=StoragePath, action="append", default=[])
    parser.add_argument("--reserved-longbench-manifest", type=StoragePath, action="append", default=[])
    parser.add_argument("--max-seeds", type=int, default=24)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--completed-shards", nargs="+", type=int)
    parser.add_argument("--seal-output", type=StoragePath, help="Use a separate prefix for a partial source seal")
    parser.add_argument("--l2-verification-model")
    args = parser.parse_args()
    if args.max_seeds < 1 or (args.writer and args.completed_shards):
        parser.error("Use a positive draw size and one way to select a completed lexical screen")
    if args.l2_verification_model is not None and not (args.writer or args.completed_shards):
        parser.error("--l2-verification-model applies to a completed lexical screen")
    root = args.root
    source = root / "p1/tf188-seeds/manifests"
    output = args.output or root / "p1/refill-1405" / FAMILY
    if args.seal_output is not None and (not args.completed_shards or args.seal_output == output):
        parser.error("--seal-output requires completed partitions and a separate output prefix")
    references = root / "t6/writer-references-v1"
    if args.writer or args.completed_shards:
        if args.completed_shards:
            completed = tuple(args.completed_shards)
            if len(set(completed)) != len(completed):
                raise ValueError("L1 partitions must be distinct")
            full = output
            output = args.seal_output or output.parent / f"{FAMILY}-ready-shards"
            stage_completed_sources(full, output, references, completed)
        else:
            wait_for_writer(args.writer)
        rows = read(output / "seed-screen-input.json")
        prepare_pairs(rows, read(output / "seed-retrieval-tfidf.json"), output, references)
        asyncio.run(
            compare(output, output / "pair-receipts", hosted=True, verification_model=args.l2_verification_model)
        )
        result = read(output / "l2-receipt.json")
        print("P1_1405_FACTS_L2", result, flush=True)
        if any(
            result[key] != CONTROL_COUNT for key in ("known_positives", "screen_positive_hits", "verified_positive_hits")
        ):
            raise ValueError("FACTS paired review failed calibration")
        eligible = source_screen_hashes(references, [(output, output)])
        selected = [
            row for row in read(output / "selection.json") if sha256(row["text"].encode()).hexdigest() in eligible
        ]
        manifest = output / "qualified-seeds.json"
        write(
            manifest,
            {
                "qualification": {
                    **read(source / FAMILY / "seeds.json")["qualification"],
                    "category_quotas": Counter(row["category"] for row in selected),
                    "eval_decontamination_receipt": str(output / "l2-receipt.json"),
                    "l2_models": read(output / "l2-models.json"),
                },
                "rows": selected,
            },
        )
        print("P1_1405_FACTS_QUALIFIED", len(qualified_seed_rows(manifest, FAMILY)), flush=True)
        return
    reserved = [
        row
        for family in (FAMILY, "longbench-v2", "mrcr")
        for row in qualified_seed_rows(source / family / "seeds.json", family)
    ]
    for prior in args.prior_manifest:
        reserved.extend(qualified_seed_rows(prior, FAMILY))
    for manifest in args.reserved_longbench_manifest:
        reserved.extend(qualified_seed_rows(manifest, "longbench-v2"))
    runs = root / "p1/fresh-v11/chat"
    effective = effective_slots(runs)

    def recorded_context(pair):
        original, status = pair
        if (
            StoragePath(original).parent.parent.name not in LONG_CONTEXT_FAMILIES
            or read(status)["terminal"] != "accepted"
        ):
            return None
        replacement = effective.get(original)
        path = StoragePath(replacement["replacement_workpiece"]) if replacement else status.parent / "workpiece.json"
        piece = WORKPIECE.validate_json(path.read_bytes())
        if piece.submission is None:
            raise ValueError("Accepted document checkpoint has no task")
        return {"text": "\n".join(text for _, text in visible_text(piece.submission.task)), "source_url": ""}

    with ThreadPoolExecutor(max_workers=12) as pool:
        reserved.extend(row for row in pool.map(recorded_context, slot_status_paths(runs, effective)) if row)
    candidates = []
    if args.publisher_stage:
        official = [stage / "parts/*.json" for stage in args.publisher_stage]
        pools = []
    else:
        official = [root / "p1/refill-1405/facts-publishers/parts/*.json"]
        pools = [read(root / "p1" / name / f"{FAMILY}.json") for name in ARCHIVES]
    for pattern in official:
        files = sorted(pattern.glob(), key=str)
        if args.publisher_stage and not files:
            raise ValueError(f"No published FACTS intake at {pattern.parent}")
        pools.extend(read(path)["rows"] for path in files)
    for pool in pools:
        for row in pool:
            if (
                seed_license_allowed(FAMILY, row)
                and FACTS_SOURCE_HOSTS.get(urlsplit(row["source_url"]).hostname or "", (None,))[0]
                == row["document_domain"]
                and (row.get("task_type") is None or row["task_type"] in REQUEST_TYPES[FAMILY])
                and row["token_count"] >= 512
            ):
                candidates.append(row)
    disjoint = document_assignments({FAMILY: candidates}, reserved=reserved).get(FAMILY, [])
    publishers = defaultdict(list)
    for row in disjoint:
        publishers[facts_publisher(row["source_url"], row["document_domain"])].append(row)
    selected = [
        row
        for group in zip_longest(*(publishers[key] for key in sorted(publishers)))
        for row in group
        if row is not None
    ][:args.max_seeds]
    selected = [
        {**row, "category": kind, "task_type": kind} for row, kind in zip(selected, cycle(sorted(REQUEST_TYPES[FAMILY])))
    ]
    write(output / "selection.json", selected)
    print(
        "P1_1405_FACTS_SELECTION",
        len(selected),
        len(disjoint),
        f"{len(candidates)}/{sum(map(len, pools))} source rows passed license and input checks",
        dict(Counter(row["document_domain"] for row in selected)),
        flush=True,
    )
    if selected:
        rows = [{**row, "id": row["seed_id"], "family": FAMILY, "repair": False, "repository": None} for row in selected]
        write(output / "seed-screen-input.json", rows)
        print("P1_1405_FACTS_RETRIEVAL", retrieval(str(output), str(references), top_k=5), flush=True)
        if not args.prepare_only:
            score_l1(output, str(references), None)


if __name__ == "__main__":
    main()
