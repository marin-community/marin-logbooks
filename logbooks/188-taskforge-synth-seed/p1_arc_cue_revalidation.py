# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Revalidate accepted ARC variants whose solver prompt used the evaluation preamble."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from p1_1405_author_publish import run_screen
from p1_1425_digest_roster import roster_workpiece
from p1_arc_direct import verified_grid_task
from p1_decon import CONTROL_COUNT, l1_reference_counts, merge_l1, read, write
from p1_direct_materialization import DirectInput, run_materialization
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_status import effective_slots, slot_status_paths
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE
from taskforge.model.workpiece import Terminal
from taskforge.stages.quality import visible_text

FAMILY = "arc-agi-2"
EVALUATION_PREAMBLE = "participating in a puzzle solving competition"


def revalidate(root, output, runtime, prior_digest=None):
    pilot = root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("The ARC cue audit requires the approved packet")
    runs = pilot / "chat"
    effective = effective_slots(runs)
    inputs = []
    missing = []
    for original, status in slot_status_paths(runs, effective):
        original_path = StoragePath(original)
        if original_path.parent.parent.name != FAMILY or read(status)["terminal"] != Terminal.ACCEPTED:
            continue
        replacement = effective.get(original)
        path = roster_workpiece(pilot, replacement["replacement_workpiece"]) if replacement else status.parent / "workpiece.json"
        piece = WORKPIECE.validate_json(path.read_bytes())
        if piece.submission is None:
            raise ValueError("The ARC slot lacks the accepted task")
        old = piece.submission
        if prior_digest is not None and old.digest != prior_digest:
            continue
        if not any(EVALUATION_PREAMBLE in text for _, text in visible_text(old.task)):
            continue
        if not replacement or old.digest != replacement["final_digest"]:
            missing.append(old.digest)
            continue
        evidence = StoragePath(replacement["replacement_seed_evidence"])
        raw = evidence.read_bytes()
        source = json.loads(raw)
        if not {"train", "test", "answer"} <= source.keys():
            missing.append(old.digest)
            continue
        if sha256(raw).hexdigest() != replacement["replacement_seed_sha256"]:
            raise ValueError("The accepted ARC seed no longer matches its prior receipt")
        rebuilt = verified_grid_task(old.task.id, source)
        if rebuilt is None or rebuilt[0].grader != old.task.grader:
            missing.append(old.digest)
            continue
        neutral, _ = rebuilt
        task = old.task.model_copy(update={
            "context": neutral.context,
            "source": old.task.source.model_copy(update={"importer_revision": neutral.source.importer_revision}),
        })
        inputs.append(DirectInput(
            key=original_path.parent.name,
            original_status=original,
            proposal=replacement["replacement_proposal"],
            prior_status=str(status),
            source_path=str(evidence),
            source_sha256=sha256(raw).hexdigest(),
            stratum=source["rule_class"],
            task=task,
            controls=old.controls,
            reviewed_digest=old.digest,
        ))
    write(output / "review-scope.json", {
        "runtime": runtime,
        "packet_sha256": FINAL_PACKET_SHA,
        "affected": [item.reviewed_digest for item in inputs],
        "cannot_rebuild_exactly": missing,
    })
    print("P1_ARC_CUE_SCOPED", len(inputs), len(missing), flush=True)
    run_materialization(root, output, runtime, FAMILY, spare_slots=min(4, len(inputs)), refill_inputs=tuple(inputs))


def screen(stage, root, output, runtime, shards):
    receipt = read(output / "receipt.json")
    if receipt["packet_sha256"] != FINAL_PACKET_SHA or receipt["runtime"] != runtime or receipt["family"] != FAMILY:
        raise ValueError("The ARC revalidation receipt has different pins")
    rows = [
        {**row, "family": FAMILY, "final_digest": row["digest"]}
        for row in receipt["items"] if row["digest"] and row["reviewed_digest"]
    ]
    if not rows:
        raise ValueError("No neutral ARC revision passed the pilot controls")
    holdout = output / "final-digest-screen"
    references = root / "t6/writer-references-v1"
    if stage != "seal":
        model = "mistralai/mistral-medium-3-5" if stage == "l2" else None
        run_screen(stage, holdout, holdout / "accepted-index.json", references, rows, None, model)
        return
    if read(holdout / "accepted-index.json") != rows:
        raise ValueError("The ARC revalidation does not match the frozen holdout index")
    if shards is not None:
        merge_l1(holdout, str(references), shards, None)
    l1 = read(holdout / "seed-decon-encoder-cpu.json")
    if l1["references"] != l1_reference_counts(references) or l1["families"][FAMILY]["submitted"] != len(rows):
        raise ValueError("The ARC revalidation needs the complete encoder receipt")
    l2 = read(holdout / "l2-receipt.json")
    if any(l2[key] != CONTROL_COUNT for key in ("known_positives", "screen_positive_hits", "verified_positive_hits")):
        raise ValueError("ARC cue revalidation failed the held-out calibration controls")
    verdicts = read(holdout / "l2-verdicts.json")
    flags = set(l1["flagged_seed_ids"])
    retained = [
        {**row, "l2_verdict": "INDEPENDENT", "l1_flag": row["workpiece"] in flags}
        for row in rows if verdicts[row["workpiece"]]["verdict"] == "INDEPENDENT"
    ]
    write(holdout / "revision-receipt.json", {
        "runtime": runtime,
        "packet_sha256": FINAL_PACKET_SHA,
        "source_finding": "solver_visible_evaluation_preamble",
        "items": retained,
    })
    print("P1_ARC_CUE_REVALIDATED", len(rows), len(retained), dict(Counter(
        row["difficulty"]["band"] for row in retained
    )), flush=True)


def combine(outputs, runtime):
    """Join the complete original scope to its independently screened revisions."""
    scope = read(outputs[0] / "review-scope.json")
    if scope["runtime"] != runtime or scope["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("ARC revision scope uses different pins")
    expected = set(scope["affected"])
    if not expected or len(expected) != len(scope["affected"]) or scope["cannot_rebuild_exactly"]:
        raise ValueError("Expected a complete set of distinct ARC source digests")
    items = {}
    receipts = []
    for output in outputs:
        path = output / "final-digest-screen/revision-receipt.json"
        payload = path.read_bytes()
        receipt = json.loads(payload)
        if receipt["runtime"] != runtime or receipt["packet_sha256"] != FINAL_PACKET_SHA:
            raise ValueError("ARC revision receipt uses different pins")
        receipts.append({"uri": str(path), "sha256": sha256(payload).hexdigest()})
        for row in receipt["items"]:
            prior = row["reviewed_digest"]
            if prior in items or prior not in expected or row["l2_verdict"] != "INDEPENDENT":
                raise ValueError("ARC source digest is duplicated, outside scope or lacks independent screening")
            items[prior] = row
    if items.keys() != expected:
        raise ValueError("ARC revision receipts do not cover every affected source")
    return {
        "runtime": runtime,
        "packet_sha256": FINAL_PACKET_SHA,
        "source_finding": "solver_visible_evaluation_preamble",
        "source_receipts": receipts,
        "items": [items[prior] for prior in sorted(expected)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("revalidate", "prepare", "l1", "l2", "seal", "combine"))
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("runtime")
    parser.add_argument("--shards", type=int)
    parser.add_argument("--prior-digest", help="Replay a single previously accepted digest")
    parser.add_argument("--source", type=StoragePath, action="append", default=[])
    args = parser.parse_args()
    if args.stage == "revalidate":
        revalidate(args.root, args.output, args.runtime, args.prior_digest)
    elif args.stage == "combine":
        if not args.source:
            parser.error("Combining ARC revalidation needs the original scope followed by the replay runs")
        receipt = combine(args.source, args.runtime)
        payload = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
        digest = sha256(payload).hexdigest()
        path = args.output / f"{digest}.json"
        path.write_bytes(payload)
        if path.read_bytes() != payload:
            raise ValueError("The saved ARC revision manifest failed readback")
        print("P1_ARC_CUE_COMBINED", len(receipt["items"]), digest, str(path), flush=True)
    else:
        if args.shards is not None and (args.stage != "seal" or args.shards < 2):
            parser.error("A replica count applies only when sealing multiple L1 partitions")
        screen(args.stage, args.root, args.output, args.runtime, args.shards)


if __name__ == "__main__":
    main()
