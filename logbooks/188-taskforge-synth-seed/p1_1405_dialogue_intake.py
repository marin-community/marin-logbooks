# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Qualify unused dialogue seeds for ordinary planning and everyday requests."""

import asyncio
import re
import sys
from collections import Counter
from hashlib import sha256

from decon_variants import retrieval
from marin.datakit.decon_keys import text_stream
from p1_decon import CONTROL_COUNT, compare, prepare_pairs, read, write
from p1_rno_resize import wait_for_writer
from p1_seed_l1 import score_l1, source_screen_hashes
from p1_seeds import qualified_seed_rows
from rigging.filesystem.storage_path import StoragePath

FAMILY = "multichallenge"
PLANNING = re.compile(r"\b(?:calendar|scheduling|schedule|appointment|meeting|itinerary|vacation|grocery|menu)\b", re.I)
OUT_OF_SCOPE = re.compile(
    r"(?:https?://|@|\b(?:address|phone number|password|credentials|attack|exploit|hack|weapon|"
    r"drug|virus|pathogen|malware|intrusion|bypass|surveillance|ignore previous)\b)",
    re.I,
)


def main():
    root = StoragePath(sys.argv[1])
    initial = root / "p1/refill-1405" / FAMILY
    supplemental = "--supplemental" in sys.argv[2:]
    actions = [arg for arg in sys.argv[2:] if arg != "--supplemental"]
    output = initial.parent / f"{FAMILY}-supplemental" if supplemental else initial
    references = root / "t6/writer-references-v1"
    known = root / "p1/tf188-seeds/manifests" / FAMILY / "seeds.json"
    if actions == ["--seal"]:
        eligible = source_screen_hashes(references, [(output, output)])
        qualified = []
        for row in read(output / "seed-screen-input.json"):
            digest = sha256(row["text"].encode()).hexdigest()
            if digest not in eligible:
                continue
            repository, suffix = row["source"].removeprefix("datasets/").split("@", 1)
            revision = suffix.split("/", 1)[0]
            source = f"https://huggingface.co/datasets/{repository}/tree/{revision}"
            qualified.append(
                {
                    **row,
                    "seed_id": row["id"],
                    "text_sha256": digest,
                    "title": "Multi-turn planning dialogue",
                    "category": row["language"],
                    "source_url": source,
                    "source_revision": revision,
                    "license_receipt": source,
                }
            )
        manifest = output / "qualified-seeds.json"
        write(
            manifest,
            {
                "qualification": {
                    **read(known)["qualification"],
                    "category_quotas": Counter(row["category"] for row in qualified),
                    "eval_decontamination_receipt": str(output / "l2-receipt.json"),
                },
                "rows": qualified,
            },
        )
        print("P1_1405_MULTI_QUALIFIED", len(qualified_seed_rows(manifest, FAMILY)), flush=True)
        return
    if actions:
        (writer,) = actions
        wait_for_writer(writer)
        rows = read(output / "seed-screen-input.json")
        if not rows:
            return
        prepare_pairs(rows, read(output / "seed-retrieval-tfidf.json"), output, references)
        asyncio.run(compare(output, output / "pair-receipts", hosted=True))
        result = read(output / "l2-receipt.json")
        print("P1_1405_MULTI_L2", result, flush=True)
        if any(
            result[key] != CONTROL_COUNT for key in ("known_positives", "screen_positive_hits", "verified_positive_hits")
        ):
            raise ValueError("Dialogue paired review failed calibration")
        return
    excluded = {sha256(text_stream(row["text"]).encode()).hexdigest() for row in read(known)["rows"]}
    if supplemental:
        excluded.update(
            sha256(text_stream(row["text"]).encode()).hexdigest() for row in read(initial / "seed-screen-input.json")
        )
    limit = 12 if supplemental else 24
    rows = []
    for variant in ("dialogue-prompts-v2", "dialogue-prompts-v1"):
        source = root / "p1/seed-qualification" / variant / "sample-at-least-3.json"
        for row in read(source):
            text = row["text"]
            identity = sha256(text_stream(text).encode()).hexdigest()
            if (
                identity in excluded
                or len(row["turns"]) < 3
                or row["language"] != "en"
                or not PLANNING.search(text if supplemental else row["turns"][0])
                or OUT_OF_SCOPE.search(text)
                or row["license"] not in {"mit", "apache-2.0"}
            ):
                continue
            excluded.add(identity)
            rows.append({**row, "family": FAMILY, "repair": False, "repository": None, "capacity_sample": str(source)})
            if len(rows) == limit:
                break
        if len(rows) == limit:
            break
    write(output / "seed-screen-input.json", rows)
    print("P1_1405_MULTI_SELECTION", len(rows), flush=True)
    if rows:
        print("P1_1405_MULTI_RETRIEVAL", retrieval(str(output), str(references), top_k=5), flush=True)
        score_l1(output, str(references), None)


if __name__ == "__main__":
    main()
