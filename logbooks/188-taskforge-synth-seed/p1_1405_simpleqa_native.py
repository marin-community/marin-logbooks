# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize newly qualified facts through the checked native P1 runner."""

import asyncio
import json
import sys
from collections import Counter
from hashlib import sha256

from p1_chat_seeds import AUTHOR_REQUESTS
from p1_decon import read, write
from p1_direct_fact_reference import corroborate
from p1_direct_materialization import (
    DirectInput,
    abandoned_slots,
    publish_acceptances,
    run_materialization,
)
from p1_factual_sources import single_valued_relation, vetted_fact
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_rno_resize import wait_for_writer
from p1_screened_status import effective_slots
from p1_seed_l1 import source_screen_hashes
from p1_seeds import authoring_record, qualified_seed_rows
from p1_simpleqa_direct import verified_fact_task
from p1_simpleqa_wikidata import CLAIMS
from p1_specialized import render_proposals
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import input_key

FAMILY = "simpleqa-verified"


def stage(root, output):
    intake = root / "p1/refill-1405" / FAMILY
    references = root / "t6/writer-references-v1"
    allowed = source_screen_hashes(references, [(intake, intake)])
    census = root / "p1/seed-qualification/simpleqa-wikidata-v1"
    capacity = read(census / "census/receipt.json")
    (claims,) = (row for row in read(census / "source-inventory.json") if row["source"] == CLAIMS)
    source = f"https://huggingface.co/datasets/{CLAIMS}/tree/{claims['revision']}"
    selected = []
    for row in read(intake / "seed-screen-input.json"):
        digest = sha256(row["text"].encode()).hexdigest()
        if digest in allowed and row.get("reference_urls") and single_valued_relation(row):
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
    if not selected:
        raise ValueError("No new facts passed the exact qualification checks")
    manifest = output / "candidate-manifest.json"
    write(
        manifest,
        {
            "qualification": {
                "family": FAMILY,
                "distinct_eligible_seeds": capacity["distinct_subjects"],
                "eligible_by_category": capacity["scope"],
                "category_quotas": Counter(row["category"] for row in selected),
                "near_duplicate": capacity["near_duplicate"],
                "eval_decontamination_receipt": str(intake / "l2-receipt.json"),
                "source_capacity_receipt": str(census / "census/receipt.json"),
            },
            "rows": selected,
        },
    )
    rows = qualified_seed_rows(manifest, FAMILY)
    print("P1_1405_SIMPLEQA_SCREENED", len(rows), sha256(manifest.read_bytes()).hexdigest(), flush=True)
    return manifest, rows


def main():
    root, runtime, writer = StoragePath(sys.argv[1]), sys.argv[2], sys.argv[3]
    wait_for_writer(writer)
    pilot = root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("The fresh facts must target the approved pilot")
    base = pilot / "direct-materialization" / FAMILY
    canary = base / "canary-fresh-1405"
    remaining = "--remaining" in sys.argv
    tail = "--tail" in sys.argv or remaining
    refill = "--refill" in sys.argv or tail
    scale = "--scale" in sys.argv or refill
    previous_scale = base / "scale-fresh-1405"
    previous_refill = base / "scale-fresh-1405-refill"
    previous_tail = base / "scale-fresh-1405-tail"
    output = canary
    for enabled, destination in (
        (scale, previous_scale),
        (refill, previous_refill),
        (tail, previous_tail),
        (remaining, base / "scale-fresh-1405-remaining"),
    ):
        if enabled:
            output = destination
    prior = canary / "receipt.json"
    occupied = effective_slots(pilot / "chat")
    slots = [(key, path) for key, path in abandoned_slots(root, FAMILY) if path not in occupied]
    earlier = {read(StoragePath(row["seed_evidence"]))["seed_id"] for row in read(prior)["items"]} if scale else set()
    if refill:
        canary_receipt = read(prior)
        included = [
            row
            for row in canary_receipt["items"]
            if row["original_status"] in occupied
            and occupied[row["original_status"]].get("final_digest") == row["digest"]
        ]
        if not included:
            raise ValueError("The final refill requires a previously published exact canary")
        prior = output / "supported-canary.json"
        write(prior, {**canary_receipt, "items": included, "accepted": len(included)})
        earlier.update(
            read(StoragePath(row["seed_evidence"]))["seed_id"] for row in read(previous_scale / "receipt.json")["items"]
        )
    if tail:
        earlier.update(
            read(StoragePath(row["seed_evidence"]))["seed_id"] for row in read(previous_refill / "receipt.json")["items"]
        )
    if remaining:
        earlier.update(
            read(StoragePath(row["seed_evidence"]))["seed_id"] for row in read(previous_tail / "receipt.json")["items"]
        )
    manifest, rows = stage(root, canary)
    if "--stage-only" in sys.argv:
        return
    uniqueness = read(root / "p1/seed-qualification/simpleqa-wikidata-v1/refill-1405/selected-receipt.json")
    if uniqueness["manifest_sha256"] != sha256(manifest.read_bytes()).hexdigest() or uniqueness["source_shards"] != 86:
        raise ValueError("The selected claim readback must cover every pinned shard and candidate")
    rows = [
        {**row, **uniqueness["verified"][row["seed_id"]]} for row in rows if row["seed_id"] in uniqueness["verified"]
    ]
    print("P1_1405_SIMPLEQA_UNIQUE", len(rows), flush=True)
    inputs = [
        {
            **authoring_record(row),
            **vetted_fact(row, set()),
            "answer": row["answer"],
            "reference_urls": row["reference_urls"],
        }
        for row in rows
        if row["seed_id"] not in earlier
    ]
    maximum = len(slots) if scale else min(2, len(slots))
    if not maximum:
        return
    rendered, _ = render_proposals(FAMILY, inputs[:maximum], AUTHOR_REQUESTS[FAMILY], output=output / "writer")
    prepared = []
    for (key, slot), row in zip(slots[: len(rendered)], rendered, strict=True):
        proposal = row["proposal"]
        evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        content = evidence.read_bytes()
        result = verified_fact_task(input_key(proposal).name, json.loads(content))
        if result is None:
            continue
        task, controls = result
        prepared.append(
            DirectInput(
                key,
                slot,
                proposal,
                slot,
                str(evidence),
                sha256(content).hexdigest(),
                json.loads(content)["world_relation"],
                task,
                controls,
            )
        )
    if not prepared:
        raise ValueError("The screened facts did not produce a native verifier")
    run_materialization(
        root,
        output,
        runtime,
        FAMILY,
        spare_slots=4 if scale else 2,
        canary_receipt=prior if scale else None,
        refill_inputs=tuple(prepared),
    )
    receipt = output / "receipt.json"
    asyncio.run(corroborate(pilot, receipt, runtime))
    count = publish_acceptances(pilot, receipt, runtime)
    print("P1_1405_SIMPLEQA_NATIVE_PUBLISHED", count, flush=True)


if __name__ == "__main__":
    main()
