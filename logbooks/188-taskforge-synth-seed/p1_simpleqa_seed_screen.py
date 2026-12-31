# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Qualify scoped SimpleQA facts from the complete regional claims census."""

import argparse
import asyncio
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import zip_longest

from decon_variants import retrieval
from p1_decon import compare, prepare_pairs, read, write
from p1_factual_sources import vetted_fact
from p1_seed_l1 import source_screen_hashes
from p1_seeds import qualified_seed_rows
from p1_simpleqa_wikidata import CLAIMS
from rigging.filesystem.storage_path import StoragePath

FAMILY = "simpleqa-verified"
SCREEN_COUNT = 144


def select_facts(shortlist: dict, withdrawn: set[tuple[str, str]], limit: int) -> list[dict]:
    groups = defaultdict(list)
    seen = set()
    for facts in shortlist.values():
        for fact in facts:
            if fact["subject"] in seen or vetted_fact(fact, withdrawn) is None:
                continue
            groups[fact["property"]].append(fact)
            seen.add(fact["subject"])
    for group in groups.values():
        group.sort(key=lambda fact: sha256(("taskforge-188:" + fact["id"]).encode()).digest())
    return [
        fact for group in zip_longest(*(groups[prop] for prop in sorted(groups))) for fact in group if fact is not None
    ][:limit]


def prepare(root: StoragePath, rejected: StoragePath, references: StoragePath) -> None:
    census = root / "census"
    receipt = read(census / "receipt.json")
    if receipt["source_shards"] != receipt["total_source_shards"]:
        raise ValueError("SimpleQA qualification needs the complete claims census")
    withdrawn = {tuple(identity) for identity in read(rejected)["facts"]}
    facts = select_facts(read(census / "shortlist.json"), withdrawn, SCREEN_COUNT)
    if len(facts) < 50:
        raise ValueError("The scoped census has fewer than 50 candidate facts")
    lexical = root / "lexical"
    rows = [{**row, "family": FAMILY, "repair": False, "repository": None} for row in facts]
    write(lexical / "seed-screen-input.json", rows)
    retrieval(str(lexical), str(references))
    comparison = root / "comparison"
    write(comparison / "seed-screen-input.json", rows)
    prepare_pairs(rows, read(lexical / "seed-retrieval-tfidf.json"), comparison, references)


def seal(root: StoragePath, references: StoragePath) -> None:
    comparison, lexical = root / "comparison", root / "lexical"
    receipt = read(root / "census/receipt.json")
    independent = source_screen_hashes(references, [(lexical, comparison)])
    (claims,) = [row for row in read(root / "source-inventory.json") if row["source"] == CLAIMS]
    source = f"https://huggingface.co/datasets/{CLAIMS}/tree/{claims['revision']}"
    selected = []
    for row in read(comparison / "seed-screen-input.json"):
        digest = sha256(row["text"].encode()).hexdigest()
        if digest in independent:
            selected.append(
                {
                    **row,
                    "seed_id": row["id"],
                    "text_sha256": digest,
                    "source_url": source,
                    "source_revision": claims["revision"],
                    "license": claims["license"],
                    "license_receipt": source,
                }
            )
    if len(selected) < 50:
        raise ValueError("Fewer than 50 selected factual seeds passed the holdout screen")
    manifest = root / "qualified" / FAMILY / "seeds.json"
    write(
        manifest,
        {
            "qualification": {
                "family": FAMILY,
                "distinct_eligible_seeds": receipt["distinct_subjects"],
                "eligible_by_category": receipt["scope"],
                "category_quotas": Counter(row["category"] for row in selected),
                "near_duplicate": receipt["near_duplicate"],
                "eval_decontamination_receipt": str(comparison / "l2-receipt.json"),
                "source_capacity_receipt": str(root / "census/receipt.json"),
            },
            "rows": selected,
        },
    )
    qualified_seed_rows(manifest, FAMILY)
    print("P1_SIMPLEQA_WORLD_QUALIFIED", len(selected), len(independent), receipt["distinct_subjects"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "judge", "seal"))
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("references", type=StoragePath)
    parser.add_argument("--withdrawn", type=StoragePath)
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.withdrawn is None:
            parser.error("Preparing the shortlist requires the reviewer withdrawals")
        prepare(args.root, args.withdrawn, args.references)
    elif args.stage == "judge":
        comparison = args.root / "comparison"
        asyncio.run(compare(comparison, comparison / "pair-receipts", hosted=True))
    else:
        seal(args.root, args.references)


if __name__ == "__main__":
    main()
