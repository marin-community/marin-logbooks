# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count additional certifiable ARC rows from the previously pinned archive."""

import argparse
import json
from collections import Counter
from hashlib import file_digest, sha256
from itertools import islice

from allowlist import prompt_text, task_rows
from decon_variants import reference_rows, retrieval
from p1_arc import FAMILY, grid_key, records
from p1_arc_direct import predictions
from p1_decon import read, write
from p1_refill_arc_inventory import SOURCE, prompt_grids, response_grid, rule_class
from p1_refill_ifbench_intake import screen_pairs
from p1_seed_l1 import source_screen_hashes
from p1_seeds import qualified_seed_rows
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import VerifyitGrader, verifyit_spec
from verifyit.spec import ExactSpec


def held_out_grids(references):
    """Load every complete ARC grid from the digest-pinned reference catalog."""
    entries = [entry for entry in read(references / "_manifest.json")["benchmarks"] if entry["name"] == FAMILY]
    if len(entries) != 1:
        raise ValueError("ARC requires the full reference catalog entry")
    (entry,) = entries
    grids = set()
    for row in reference_rows(references, entry):
        observed = {
            grid_key(json.loads(line.strip()))
            for line in row["text"].splitlines() if line.strip().startswith("[[")
        }
        if not observed:
            raise ValueError("ARC holdout row has no parseable grids")
        grids.update(observed)
    return grids


def puzzle_identity(examples, puzzle):
    return tuple(sorted(examples)), puzzle


def original_identities(manifests):
    used = set()
    for manifest in manifests:
        for record in records(qualified_seed_rows(manifest, FAMILY)):
            examples = [(grid_key(pair["input"]), grid_key(pair["output"])) for pair in record["train"]]
            used.add(puzzle_identity(examples, grid_key(record["test"])))
    return used


def certify(examples, puzzle, answer, held_out):
    """Require independent grids and unanimous predictions for the pinned output."""
    inputs = {before for before, _ in examples}
    grids = inputs | {after for _, after in examples} | {puzzle, answer}
    if grids & held_out:
        return [], "grid_holdout_overlap"
    if len(inputs) < 2 or len(inputs) != len(examples) or puzzle in inputs:
        return [], "reused_input"
    fitted = list(predictions(examples, puzzle))
    if {grid for grid, _ in fitted} != {answer}:
        return [], "no_unique_witness"
    return [witness for _, witness in fitted], None


def seal(references, source, output):
    eligible = source_screen_hashes(references, [(output, output)])
    rows = [row for row in read(output / "seed-screen-input.json") if row["text_sha256"] in eligible]
    if not rows:
        raise ValueError("The fresh ARC draw has no independent seeds")
    manifest = output / "qualified-seeds.json"
    write(manifest, {
        "qualification": {
            **read(source)["qualification"],
            "version": "p1-arc-refill-2227",
            "category_quotas": dict(Counter(row["category"] for row in rows)),
            "rule_distribution": dict(Counter(row["rule"] for row in rows)),
            "eval_decontamination_receipt": str(output / "l2-receipt.json"),
            "l1_decontamination_receipt": str(output / "seed-decon-encoder-cpu.json"),
            "l2_verdicts_receipt": str(output / "l2-verdicts.json"),
            "l2_summary": read(output / "l2-receipt.json"),
            "fresh_draw": str(output / "arc-grid-screen.json"),
        },
        "rows": rows,
    })
    checked = qualified_seed_rows(manifest, FAMILY)
    list(records(checked))
    print("P1_ARC_FRESH_QUALIFIED", len(checked), checked[0]["seed_qualification"]["sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("--rows", type=int, default=2500)
    parser.add_argument("--output", type=StoragePath)
    parser.add_argument("--prior", type=StoragePath, action="append", default=[])
    parser.add_argument("--stage", choices=("prepare", "l2", "seal"), default="prepare")
    parser.add_argument("--l2-verification-model")
    args = parser.parse_args()
    if args.stage != "prepare" and not args.output:
        parser.error("Screening and sealing require the prepared output")
    source = args.root / "p1/tf188-seeds/manifests/arc-agi-2/seeds-v2.json"
    references = args.root / "t6/writer-references-v1"
    if args.stage == "l2":
        screen_pairs(args.root, args.output, args.l2_verification_model)
        return
    if args.stage == "seal":
        seal(references, source, args.output)
        return
    manifest = read(source)
    archive = StoragePath(manifest["qualification"]["eval_decontamination_receipt"]).parent
    archived = [row for row in read(archive / "seed-screen-input.json") if row["source_id"] == SOURCE]
    ((uri, digest),) = {(row["source_uri"], row["source_sha256"]) for row in archived}
    capacity_path = StoragePath(manifest["qualification"]["source_capacity_receipt"])
    capacity = read(capacity_path)
    (source_capacity,) = [entry for entry in capacity["sources"] if entry["id"] == SOURCE]
    if (
        source_capacity["final_tasks_uri"] != uri
        or source_capacity["final_tasks_sha256"] != digest
        or source_capacity["grid_overlap_excluded"] != 0
        or capacity["eval_grid_hashes_checked"] <= 0
    ):
        raise ValueError("The pinned source is not covered by the original exact grid screen")
    excluded = {row["task_id"] for row in archived}
    fs, key = filesystem_for(uri)
    with fs.open(key, "rb", cache_type="none") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("ARC source differs from the qualified archive pin")
    counts = Counter()
    seen = original_identities([source, *args.prior]) if args.output else set()
    held_out = held_out_grids(references) if args.output else set()
    selected = []
    for position, task in enumerate(islice(task_rows(uri, full_task=True), args.rows)):
        if task["id"] in excluded:
            counts["already_screened"] += 1
            continue
        try:
            examples, puzzle = prompt_grids(prompt_text(task))
            grader = verifyit_spec(VerifyitGrader.model_validate(task["grader"]))
            if not isinstance(grader, ExactSpec) or len(grader.expected) != 1:
                raise ValueError("ARC reference is not a single grid")
            answer = response_grid(grader.expected[0])
        except (ValueError, TypeError):
            counts["unusable_source_row"] += 1
            continue
        identity = puzzle_identity(examples, puzzle)
        if identity in seen:
            counts["duplicate"] += 1
            continue
        seen.add(identity)
        witnesses, decline = certify(examples, puzzle, answer, held_out)
        if decline:
            counts[decline] += 1
            continue
        counts["unscreened_candidate"] += 1
        if not args.output:
            continue
        identifier = sha256(f"{SOURCE}:{digest}:{task['id']}".encode()).hexdigest()
        text = json.dumps({
            "train": [{"input": before, "output": after} for before, after in examples],
            "test": puzzle,
            "answer": answer,
        }, sort_keys=True)
        selected.append({
            **{key: archived[0][key] for key in (
                "source_id", "source_uri", "source_url", "source_revision", "license", "license_receipt", "category",
            )},
            "id": identifier,
            "seed_id": identifier,
            "family": FAMILY,
            "repair": False,
            "task_id": task["id"],
            "source_row": position,
            "source_sha256": digest,
            "title": "Grid transformation with training examples",
            "text": text,
            "text_sha256": sha256(text.encode()).hexdigest(),
            "rule": rule_class(witnesses[0]),
            "witnesses": witnesses,
        })
    print("P1_ARC_FRESH_CAPACITY", counts.total(), dict(counts), flush=True)
    if args.output:
        if not selected:
            raise ValueError("No fresh native ARC seeds passed the grid screen")
        write(args.output / "seed-screen-input.json", selected)
        write(args.output / "arc-grid-screen.json", {
            "counts": dict(counts),
            "held_out_distinct_grids": len(held_out),
            "reference_catalog_sha256": sha256((references / "_manifest.json").read_bytes()).hexdigest(),
            "source_sha256": digest,
            "source_capacity_sha256": sha256(capacity_path.read_bytes()).hexdigest(),
            "original_eval_grid_hashes_checked": capacity["eval_grid_hashes_checked"],
        })
        print("P1_ARC_FRESH_PREPARED", len(selected), retrieval(str(args.output), str(references), top_k=5), flush=True)


if __name__ == "__main__":
    main()
