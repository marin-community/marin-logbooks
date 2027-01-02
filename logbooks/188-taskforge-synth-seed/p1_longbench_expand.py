# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare fresh LongBench excerpts from the qualified public-domain Datakit census."""

import argparse
import asyncio
import json
from collections import Counter
from hashlib import sha256

from decon_variants import retrieval
from p1_decon import compare, prepare_pairs, project_screened, read, write
from p1_document_registry import document_assignments
from p1_lce_seed_capacity import load_manifest
from p1_long_seed_screen import excerpt_rows
from p1_long_seed_shortlist import LENGTHS, shortlist
from p1_longbench_refill_reserve import reserved_documents
from p1_modern_documents import EXCLUDED
from p1_seeds import qualified_seed_rows
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

FAMILY = "longbench-v2"


def prepare(args, references):
    manifests = args.root / "p1/tf188-seeds/manifests"
    source = manifests / FAMILY / "seeds.json"
    qualification = read(source)["qualification"]
    census_receipt = StoragePath(qualification["source_capacity_receipt"])
    census = read(census_receipt)
    tokenizer_manifest, checksum = load_manifest()
    if census["tokenizer_manifest_sha256"] != checksum or census["tokenizer"] != tokenizer_manifest["tokenizer"]:
        raise ValueError("LongBench excerpt generation differs from its census tokenizer pin")
    legacy_lexical = StoragePath(qualification["l1_decontamination_receipt"]).parent
    old_ids = {row["seed_id"] for row in read(legacy_lexical / "seed-screen-input.json")}
    registered = [
        *qualified_seed_rows(source, FAMILY),
        *qualified_seed_rows(manifests / "facts-grounding-v2/seeds.json", "facts-grounding-v2"),
        *qualified_seed_rows(manifests / "mrcr/seeds.json", "mrcr"),
        *(row for path in args.reserved_longbench for row in qualified_seed_rows(path, FAMILY)),
        *(row for path in args.reserved_facts for row in qualified_seed_rows(path, "facts-grounding-v2")),
    ]
    reserved_digests = {}
    for draw in args.reserved_draw:
        path = draw / "seed-screen-input.json"
        payload = path.read_bytes()
        records = json.loads(payload)
        if not records or any(row["family"] != "long-document" or not row["seed_id"] for row in records):
            raise ValueError("A prior LongBench draw lacks its screened source identities")
        registered.extend(records)
        reserved_digests[str(path)] = sha256(payload).hexdigest()
    old_ids.update(row["seed_id"] for row in registered)
    eligible = shortlist(
        census_receipt.parent,
        per_source=args.per_source,
        target_lengths=(LENGTHS[0],),
        excluded_ids=frozenset(old_ids),
    )
    tokenizer = AutoTokenizer.from_pretrained(census["tokenizer"], token=False)
    excerpts = [
        {**row, "source_url": f"{row['source_parquet']}#row={row['source_row']}"}
        for row in excerpt_rows(eligible, tokenizer, redact_contacts=True)
        if not EXCLUDED.search(row["text"])
    ]
    accepted_documents = list(reserved_documents(args.root / "p1/fresh-v11", args.roster_sha256))
    selected = document_assignments({FAMILY: excerpts}, [*registered, *accepted_documents]).get(FAMILY, [])
    if not selected:
        raise ValueError("The extended census draw has no disjoint source excerpts")
    write(args.output / "seed-screen-input.json", selected)
    write(args.output / "source-draw.json", {
        "source_capacity_receipt": str(census_receipt),
        "roster_sha256": args.roster_sha256,
        "count_drawn": len(eligible),
        "count_selected": len(selected),
        "source_counts": Counter(row["source"] for row in selected),
        "excluded_prior_seed_ids": len(old_ids),
        "reserved_draws": reserved_digests,
    })
    retrieval(str(args.output), str(references), top_k=5)
    prepare_pairs(selected, read(args.output / "seed-retrieval-tfidf.json"), args.output, references)
    print("P1_LONGBENCH_NEW_SOURCE_DRAW", len(eligible), len(selected), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "l2", "project"))
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--roster-sha256")
    parser.add_argument("--per-source", type=int, default=20)
    parser.add_argument("--reserved-longbench", type=StoragePath, action="append", default=[])
    parser.add_argument("--reserved-facts", type=StoragePath, action="append", default=[])
    parser.add_argument("--reserved-draw", type=StoragePath, action="append", default=[])
    parser.add_argument("--projection", type=StoragePath)
    parser.add_argument("--l1-shards", type=int)
    args = parser.parse_args()
    references = args.root / "t6/writer-references-v1"
    if args.stage == "prepare":
        if not args.roster_sha256 or args.per_source < 1:
            parser.error("Preparation requires the accepted roster SHA and a positive source draw")
        prepare(args, references)
    elif args.stage == "l2":
        asyncio.run(compare(
            args.output, args.output / "pair-receipts", hosted=True,
            verification_model="mistralai/mistral-medium-3-5",
        ))
    else:
        if args.projection is None or args.projection == args.output or not args.l1_shards:
            parser.error("Projection requires a separate destination and the L1 replica count")
        project_screened(args.output, args.projection, references, args.l1_shards, flat=True, seed_only=True)


if __name__ == "__main__":
    main()
