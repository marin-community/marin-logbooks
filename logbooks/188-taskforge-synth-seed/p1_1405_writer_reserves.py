# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canary fresh authoring from screened chat seeds that the pilot did not use."""

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from iris.cluster.client.job_info import get_job_info
from p0_driver import drive
from p1_chat_seeds import AUTHOR_REQUESTS, records
from p1_decon import read, write
from p1_direct_materialization import abandoned_slots
from p1_document_registry import document_assignments
from p1_documents import DOCUMENT_INSTRUCTIONS, document_has_visible_cue, document_records
from p1_rno_native_remaining import archived_receipts
from p1_science import PHYSICS_TUPLE, SPECS
from p1_screened_status import effective_slots
from p1_seeds import authoring_record, qualified_seed_rows
from p1_specialized import render_proposals, seal_proposals
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, difficulty_receipt


def used_sources(root, family):
    pilot = root / "p1/fresh-v11"
    direct = pilot / "direct-materialization" / family
    initial = (
        root / f"p1/driver-inputs/chat/v11-fresh-{family}-*/sample.json",
        pilot / f"chat/driver-inputs/v11-fresh-{family}-*/sample.json",
        pilot / f"driver-inputs/v11-fresh-{family}-*/sample.json",
    )
    proposals = {row["proposal"] for pattern in initial for sample in pattern.glob() for row in read(sample)["sample"]}
    proposals.update(
        item["proposal"]
        for _, receipt in archived_receipts(direct)
        for item in receipt.get("items", ())
        if "proposal" in item
    )
    seeds = set()
    for proposal in proposals:
        path = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        if path.exists():
            row = read(path)
            if row.get("seed_id"):
                seeds.add(row["seed_id"])
    for sample in (direct / f"*/writer/{family}/rendered-sample.json").glob():
        seeds.update(row["seed_id"] for row in read(sample))
    return seeds


def family_records(family, rows):
    if family in SPECS:
        return SPECS[family], [{**authoring_record(row), "excerpt": row["text"]} for row in rows]
    if family in DOCUMENT_INSTRUCTIONS:
        if family == "longbench-v2":
            rows = [row for row in rows if not document_has_visible_cue(row["text"])]
        return DOCUMENT_INSTRUCTIONS[family], list(document_records(rows, family))
    return AUTHOR_REQUESTS[family], list(records(rows, family))


def verify_published_canary(path, family, indexed_digests=None):
    receipt = read(path)
    if not receipt["items"] or receipt["family"] != family:
        raise ValueError("A later scale wave requires a published canary digest")
    if indexed_digests is not None and any(row["final_digest"] not in indexed_digests for row in receipt["items"]):
        raise ValueError("The canary snapshot must be part of the pilot's accepted roster")


def main():
    root, family = StoragePath(sys.argv[1]), sys.argv[2]
    options = sys.argv[3:]
    resume = "--resume-held" in options
    resume_staged = "--resume-staged" in options
    if resume and resume_staged:
        raise ValueError("Choose either held workpieces or the staged proposal wave to resume")
    scale = "--scale" in options
    modes = ("math", "numeric") if "--numeric-verifiers" in options else None
    if "--math-only" in options:
        if family != "imo-answerbench" or modes is not None:
            raise ValueError("The strict math-only refill applies to AnswerBench")
        modes = ("math",)
    physics_tuple = "--physics-tuple" in options
    if physics_tuple:
        if family != "physics-verified" or modes is not None:
            raise ValueError("The tuple mode applies to the multipart Physics canary")
        modes = ("math",)
    iteration = next((int(value) for value in options if value.isdigit()), 1)
    candidate_count = next(
        (int(option.removeprefix("--candidate-count=")) for option in options if option.startswith("--candidate-count=")),
        None,
    )
    if candidate_count is not None and (family != "imo-answerbench" or scale or not 1 <= candidate_count <= 4):
        raise ValueError("A bounded alternate draw applies only to the unfilled AnswerBench canary")
    canary_iteration = next(
        (int(option.removeprefix("--canary=")) for option in options if option.startswith("--canary=")),
        iteration,
    )
    if not 1 <= canary_iteration <= iteration:
        raise ValueError("Scale requires a canary from its own or an earlier iteration")
    canary_screen = next(
        (option.removeprefix("--canary-screen=") for option in options if option.startswith("--canary-screen=")),
        None,
    )
    if canary_screen is not None and (
        not scale or canary_iteration == iteration or not canary_screen.replace("-", "").isalnum()
    ):
        raise ValueError("A named canary screen requires an earlier canary and a distinct scale wave")
    pilot = root / "p1/fresh-v11"
    earlier = pilot / "reauthor/refill-1405" / family
    sampled = earlier if iteration == 1 else earlier.parent / f"{family}-r{iteration}"
    run = earlier.parent / f"{family}-scale-r{iteration}" if scale else sampled
    writer = run / "writer" / family
    sample = writer / "sample.json"
    job = get_job_info()
    retry = resume_staged or (job is not None and job.attempt_id > 0 and sample.exists())
    if resume or retry:
        rendered = read(sample)["sample"]
        validate(root, family, run, rendered, resume=resume, retry=retry, modes=modes)
        return
    source = root / "p1/tf188-seeds/manifests" / family
    manifest = source / ("seeds-v2.json" if family == "physics-verified" else "seeds.json")
    for option in options:
        if option.startswith("--source="):
            manifest = StoragePath(option.removeprefix("--source="))
    used = used_sources(root, family)
    if scale:
        canary = earlier if canary_iteration == 1 else earlier.parent / f"{family}-r{canary_iteration}"
        measured = read(canary / "canary-receipt.json")
        if not measured["outcomes"].get("accepted"):
            raise ValueError("Scale requires a verified canary acceptance")
        if canary_iteration != iteration:
            screened = f"final-digest-screen-{canary_screen}" if canary_screen else "final-digest-screen"
            indexed_digests = None
            if canary_screen:
                indexed_digests = {
                    row["final_digest"] for row in effective_slots(pilot / "chat").values()
                    if row.get("family") == family and row.get("final_digest")
                }
            verify_published_canary(canary / screened / "receipt.json", family, indexed_digests)
    canary_runs = [earlier if i == 1 else earlier.parent / f"{family}-r{i}" for i in range(1, iteration + int(scale))]
    scale_runs = [earlier.parent / f"{family}-scale-r{i}" for i in range(1, iteration)]
    for previous in (*canary_runs, *scale_runs):
        previous_inputs = previous / "writer" / family / "rendered-sample.json"
        if previous_inputs.exists():
            used.update(row["seed_id"] for row in read(previous_inputs))
    occupied = effective_slots(pilot / "chat")
    open_slots = [status for _, status in abandoned_slots(root, family) if status not in occupied]
    available = [row for row in qualified_seed_rows(manifest, family) if row["seed_id"] not in used]
    domain = next(
        (option.removeprefix("--source-domain=") for option in options if option.startswith("--source-domain=")),
        None,
    )
    if domain:
        available = [row for row in available if row.get("domain") == domain]
    if family == "simpleqa-verified":
        available = [
            row
            for row in available
            if row.get("same_label_candidates") == row.get("relation_candidates") == 1 and row.get("reference_urls")
        ]
    instruction, candidates = family_records(family, available)
    if physics_tuple:
        instruction = PHYSICS_TUPLE
    if family == "imo-answerbench" and modes == ("math",):
        instruction += (
            " State a new exact-integer problem with at least two interacting instance-specific constraints. "
            "Confirm the published input and answer against the full worked derivation. Keep the exact integer "
            "in the canonical reply and positive control. Grade that reply with the finished specification. "
            "When it and the wrong-answer control pass, submit the same specification and controls."
        )
    if family == "facts-grounding-v2":
        longbench = root / "p1/tf188-seeds/manifests/longbench-v2/seeds.json"
        allowed = document_assignments(
            {
                family: available,
                "longbench-v2": qualified_seed_rows(longbench, "longbench-v2"),
            }
        ).get(family, [])
        allowed_ids = {row["seed_id"] for row in allowed}
        candidates = [row for row in candidates if row["seed_id"] in allowed_ids]
    plan = {
        "used_seeds": len(used),
        "unused_qualified_seeds": len(available),
        "ready_source_rows": len(candidates),
        "open_slots": len(open_slots),
        "source": str(manifest),
    }
    print("P1_1405_WRITER_SUPPLY", family, json.dumps(plan, sort_keys=True), flush=True)
    if "--inventory-only" in options:
        return
    write(run / "source-inventory.json", plan)
    if not open_slots or not candidates:
        return
    selections = candidates[: candidate_count or min(12 if scale else 2, len(open_slots))]
    rendered, seeds = render_proposals(family, selections, instruction, output=run / "writer")
    seal_proposals(family, writer, rendered, seeds, set(), primary_count=len(selections))
    validate(root, family, run, rendered, resume=False, modes=modes)


def validate(root, family, run, rendered, *, resume, modes, retry=False):
    groups = {
        (family, role, None): [row["proposal"] for row in rendered[position::2]]
        for position, role in enumerate(("deepseek", "mistral"))
        if rendered[position::2]
    }
    permits = min(4, len(rendered))
    print("P1_1405_WRITER_CANARY_START", family, len(rendered), flush=True)
    with TemporaryDirectory(prefix="chat-refill-") as directory:
        asyncio.run(
            drive(
                root,
                run,
                groups,
                Path(directory),
                "chat",
                False,
                resume,
                None,
                True,
                stage="p1",
                wave="v11-refill-1405",
                quality_checks=True,
                packet_judge=True,
                together_teachers=True,
                shared_phase_slots=permits,
                chat_concurrency=permits,
                preserve_driver_index=resume or retry,
                register_missing_cohorts=retry,
                allowed_verifier_modes=modes,
            )
        )
    outcomes, bands = Counter(), Counter()
    for path in (run / "v11-*/*/*/workpiece.json").glob():
        piece = WORKPIECE.validate_json(path.read_bytes())
        outcomes[str(piece.terminal)] += 1
        if str(piece.terminal) == "accepted":
            bands[difficulty_receipt(piece.difficulty)["band"]] += 1
    terminal = {"outcomes": outcomes, "bands": bands}
    write(run / "canary-receipt.json", terminal)
    print("P1_1405_WRITER_CANARY", family, json.dumps(terminal, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
