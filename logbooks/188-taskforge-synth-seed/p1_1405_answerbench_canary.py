# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal the newly screened math seeds and canary their normal P1 authoring path."""

import asyncio
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from p0_driver import drive
from p1_chat_seeds import AUTHOR_REQUESTS, records
from p1_decon import read, write
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_rno_resize import wait_for_writer
from p1_seed_capacity import NUMINA_LICENSE, NUMINA_REPO, NUMINA_REVISION
from p1_seed_l1 import source_screen_hashes
from p1_seeds import family_quality_inputs, qualified_seed_rows
from p1_specialized import render_proposals, seal_proposals
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, difficulty_receipt


def main():
    root = StoragePath(sys.argv[1])
    resume = "--resume-held" in sys.argv[2:]
    next_draw = "--next" in sys.argv[2:]
    modes = ("math",) if "--math-only" in sys.argv[2:] else None
    draw_index = next(
        (int(argument.removeprefix("--draw=")) for argument in sys.argv[2:] if argument.startswith("--draw=")),
        2 if next_draw else 1,
    )
    if draw_index < 1:
        raise ValueError("The AnswerBench draw index must start at one")
    for writer in (argument for argument in sys.argv[2:] if not argument.startswith("--")):
        wait_for_writer(writer)
    pilot = root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("The canary requires the exact approved packet")
    family = "imo-answerbench"
    stage = root / "p1/refill-1305" / family
    refs = root / "t6/writer-references-v1"
    independent = source_screen_hashes(refs, [(stage, stage)])
    pin = f"https://huggingface.co/datasets/{NUMINA_REPO}/tree/{NUMINA_REVISION}"
    rows = [
        {**row, "title": f"{row['category']} competition seed", "source_url": pin,
         "source_revision": NUMINA_REVISION, "license": NUMINA_LICENSE, "license_receipt": pin}
        for row in read(stage / "selection.json") if row["text_sha256"] in independent
    ]
    if len(rows) < 2:
        raise ValueError("Fewer than two fresh AnswerBench seeds passed both tiers")
    prior = root / "p1/tf188-seeds/manifests" / family / "seeds-v2.json"
    qualification = {
        **read(prior)["qualification"], "category_quotas": Counter(row["category"] for row in rows),
        "eval_decontamination_receipt": str(stage / "l2-receipt.json"),
        "encoder_receipt": str(stage / "seed-decon-encoder-cpu.json"),
    }
    manifest = stage / "qualified-seeds.json"
    write(manifest, {"qualification": qualification, "rows": rows})
    qualified = qualified_seed_rows(manifest, family)
    print("P1_1405_ANSWERBENCH_QUALIFIED", len(qualified), sha256(manifest.read_bytes()).hexdigest(), flush=True)
    author = stage / ("canary" if draw_index == 1 else f"canary-r{draw_index}")
    inputs = author / "writer"
    writer = inputs / family
    sealed = writer / "sample.json"
    if not sealed.exists():
        start = 2 * (draw_index - 1)
        draw = qualified[start : start + 2]
        if len(draw) != 2:
            raise ValueError("This canary needs two unused qualified AnswerBench seeds")
        instructions = AUTHOR_REQUESTS[family]
        if draw_index > 2:
            instructions += (
                " Build a new competition problem with one exact scalar answer. Keep intermediate values "
                "and the derivation private. Use a VerifyIt MathSpec with the same scalar in its expected "
                "value, canonical reply and positive control. Submit after the exact-reference and negative checks pass."
            )
        if modes == ("math",):
            instructions += (
                " Make the derivation depend on an interaction between at least two constraints specific to "
                "your new instance. Applying a textbook theorem directly or changing its constants is insufficient. "
                "Keep the instance-specific argument in the worked reference and submit one scalar."
            )
        rendered, seeds = render_proposals(
            family, records(draw, family), instructions, output=inputs,
        )
        seal_proposals(family, writer, rendered, seeds, set(), primary_count=2)
    sample = read(sealed)["sample"]
    family_quality_inputs(family, sample)
    groups = {
        (family, role, None): [row["proposal"]]
        for role, row in zip(("deepseek", "mistral"), sample, strict=True)
    }
    with TemporaryDirectory(prefix="answerbench-refill-") as directory:
        asyncio.run(drive(
            root, author, groups, Path(directory), "chat", False, resume, None, True,
            stage="p1", wave="v11-answerbench-refill", quality_checks=True,
            packet_judge=True, together_teachers=True, shared_phase_slots=2, chat_concurrency=2,
            preserve_driver_index=resume, allowed_verifier_modes=modes,
        ))
    outcomes, bands = Counter(), Counter()
    for path in (author / "v11-*/*/*/workpiece.json").glob():
        piece = WORKPIECE.validate_json(path.read_bytes())
        outcomes[str(piece.terminal)] += 1
        if str(piece.terminal) == "accepted":
            bands[difficulty_receipt(piece.difficulty)["band"]] += 1
    result = {"outcomes": outcomes, "bands": bands, "qualified_manifest": str(manifest),
              "packet_sha256": FINAL_PACKET_SHA}
    write(author / "receipt.json", result)
    print("P1_1405_ANSWERBENCH_CANARY", json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
