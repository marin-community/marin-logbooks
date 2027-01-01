# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draw a balanced PDBThink reserve from the pinned structural census."""

import argparse
import asyncio
from collections import Counter
from hashlib import sha256

from decon_variants import retrieval
from p1_decon import compare, prepare_pairs, read, write
from p1_seed_l1 import source_screen_hashes
from p1_seeds import qualified_seed_rows
from pdbthink_briefs import CAPABILITIES
from rigging.filesystem.storage_path import StoragePath

FAMILY = "pdbthink"
POOL_SHA = "2a658a6e063df25387b9bbac4e79fd57423e53373cc772cc4be7945ac3710481"
DRAW_PER_CAPABILITY = 24


def prepare(manifest: StoragePath, reference: StoragePath, output: StoragePath) -> None:
    rows = qualified_seed_rows(manifest, FAMILY)
    if any(row["seed_qualification"]["sha256"] != POOL_SHA for row in rows):
        raise ValueError("Unexpected PDBThink structural manifest digest")
    contract = read(manifest)["qualification"]
    prior = StoragePath(contract["l1_decontamination_receipt"]).parent
    measured = read(prior / "seed-screen-input.json")
    used_hashes = {sha256(row["text"].encode()).hexdigest() for row in measured}
    used_accessions = {row["structure_id"] for row in rows if row["text_sha256"] in used_hashes}
    counts = Counter()
    candidates = []
    for row in sorted(rows, key=lambda row: sha256(f"refill-1830:{row['seed_id']}".encode()).digest()):
        accession, category = row["structure_id"], row["category"]
        if accession in used_accessions or counts[category] == DRAW_PER_CAPABILITY:
            continue
        used_accessions.add(accession)
        counts[category] += 1
        candidates.append({
            **row, "id": f"pdbthink/{row['seed_id']}", "family": FAMILY, "repair": False, "repository": None,
        })
        if len(candidates) == DRAW_PER_CAPABILITY * len(CAPABILITIES):
            break
    if counts != Counter(dict.fromkeys(CAPABILITIES, DRAW_PER_CAPABILITY)):
        raise ValueError("PDBThink source draw lacks new, distinct accessions in each capability")
    write(output / "seed-screen-input.json", candidates)
    stats = retrieval(str(output), str(reference), top_k=5)
    prepare_pairs(candidates, read(output / "seed-retrieval-tfidf.json"), output, reference)
    print("P1_PDBTHINK_REFILL_DRAW", len(candidates), dict(counts), stats, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "l2", "seal"))
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--l2-verification-model")
    args = parser.parse_args()
    manifest = args.root / "p1/tf188-seeds/manifests/pdbthink/seeds-v3.json"
    references = args.root / "t6/writer-references-v1"
    if args.stage == "prepare":
        if (args.output / "seed-screen-input.json").exists():
            raise ValueError("PDBThink draw is already stored")
        prepare(manifest, references, args.output)
    elif args.stage == "l2":
        asyncio.run(compare(
            args.output, args.output / "pair-receipts", hosted=True, verification_model=args.l2_verification_model
        ))
    else:
        independent = source_screen_hashes(references, [(args.output, args.output)])
        draw = read(args.output / "seed-screen-input.json")
        rows = [
            {key: value for key, value in row.items() if key != "seed_qualification"}
            for row in draw if row["text_sha256"] in independent
        ]
        counts = Counter(row["category"] for row in rows)
        if any(not counts[category] for category in CAPABILITIES):
            raise ValueError("New screened PDBThink draw lost a structural capability")
        path = args.output / "qualified-seeds.json"
        write(path, {
            "qualification": {
                **read(manifest)["qualification"],
                "version": "p1-refill-1830",
                "category_quotas": counts,
                "row_counts_per_category": counts,
                "l1_decontamination_receipt": str(args.output / "seed-decon-encoder-cpu.json"),
                "eval_decontamination_receipt": str(args.output / "l2-receipt.json"),
                "l2_verdicts_receipt": str(args.output / "l2-verdicts.json"),
                "l2_summary": read(args.output / "l2-receipt.json"),
                "l2_models": read(args.output / "l2-models.json"),
                "screening": {
                    "sample_rows": len(draw),
                    "l1_flagged": len(read(args.output / "seed-decon-encoder-cpu.json")["flagged_seed_ids"]),
                    "excluded_seed_ids": sorted(row["seed_id"] for row in draw if row["text_sha256"] not in independent),
                },
            },
            "rows": rows,
        })
        print("P1_PDBTHINK_REFILL_QUALIFIED", len(qualified_seed_rows(path, FAMILY)), dict(counts),
              sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
