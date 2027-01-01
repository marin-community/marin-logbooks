# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage unseen referenced claims for exact uniqueness and held-out screening."""

import asyncio
import json
import sys
from collections import Counter

from decon_variants import retrieval
from p1_decon import CONTROL_COUNT, compare, prepare_pairs, read, write
from p1_factual_sources import single_valued_relation
from p1_rno_resize import wait_for_writer
from p1_round_five import ASTRONOMY_PROPERTIES
from p1_seed_l1 import score_l1
from rigging.filesystem.storage_path import StoragePath


def main():
    root = StoragePath(sys.argv[1])
    family = "simpleqa-verified"
    output = root / "p1/refill-1405" / family
    references = root / "t6/writer-references-v1"
    if len(sys.argv) > 2:
        wait_for_writer(sys.argv[2])
        rows = read(output / "seed-screen-input.json")
        prepare_pairs(rows, read(output / "seed-retrieval-tfidf.json"), output, references)
        asyncio.run(compare(output, output / "pair-receipts", hosted=True))
        receipt = read(output / "l2-receipt.json")
        print("P1_1405_SIMPLEQA_L2", json.dumps(receipt), flush=True)
        if any(
            receipt[key] != CONTROL_COUNT
            for key in (
                "known_positives",
                "screen_positive_hits",
                "verified_positive_hits",
            )
        ):
            raise ValueError("SimpleQA paired review failed calibration")
        return
    source = root / "p1/seed-qualification/simpleqa-wikidata-v1"
    census = read(source / "census/receipt.json")
    if census["source_shards"] != census["total_source_shards"]:
        raise ValueError("SimpleQA refill requires the complete pinned census")
    old = source / "qualified" / family / "seeds.json"
    seen_ids, seen_subjects = set(), set()
    for manifest in (old, root / "p1/tf188-seeds/manifests" / family / "seeds.json"):
        if manifest.exists():
            for row in read(manifest)["rows"]:
                seen_ids.add(row["seed_id"])
                if row.get("subject"):
                    seen_subjects.add(row["subject"])
    shortlist = read(source / "census/shortlist.json")
    rows = []
    counts = Counter()
    for facts in shortlist.values():
        for fact in facts:
            prop = fact.get("property")
            if (
                prop not in ASTRONOMY_PROPERTIES
                or not single_valued_relation(fact)
                or not fact.get("reference_urls")
                or fact["id"] in seen_ids
                or fact["subject"] in seen_subjects
                or counts[prop] >= 24
            ):
                continue
            seen_ids.add(fact["id"])
            seen_subjects.add(fact["subject"])
            counts[prop] += 1
            rows.append({**fact, "family": family, "repair": False, "repository": None})
    write(output / "seed-screen-input.json", rows)
    print("P1_1405_SIMPLEQA_CLAIMS", json.dumps({"staged": len(rows), "by_property": counts}), flush=True)
    if rows:
        results = retrieval(str(output), str(references), top_k=5)
        print("P1_1405_SIMPLEQA_RETRIEVAL", json.dumps(results), flush=True)
        score_l1(output, str(references), None)


if __name__ == "__main__":
    main()
