# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure native ARC witness supply in the previously screened transductive archive."""

import argparse
import json
import re
from ast import literal_eval
from collections import Counter
from hashlib import file_digest, sha256
from itertools import islice

from allowlist import prompt_text, task_rows
from p1_arc import grid_key
from p1_arc_direct import predictions
from p1_decon import read, write
from p1_seed_l1 import source_screen_hashes
from p1_seeds import qualified_seed_rows
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import VerifyitGrader, verifyit_spec
from verifyit.spec import ExactSpec

SOURCE = "TaskTrove:laion__nemotron-gym-arc-agi-transductive-v3"
FAMILY = "arc-agi-2"
LABEL = re.compile(r"^[ \t]*(Input|Output|Test Input)[ \t]*:?[ \t]*$", re.MULTILINE | re.IGNORECASE)
ROW = re.compile(r"(?:[0-9]+|[0-9](?:[ \t]+[0-9])+)")


def rule_class(witness: str) -> str:
    geometry, _, colors = witness.partition(", palette=")
    palette_changes = any(old != new for old, new in literal_eval(colors).items())
    geometry_changes = geometry != "quarter_turns=0, reflected=False, crop_background=None"
    if geometry_changes and palette_changes:
        return "COMPOSITION"
    return "SYMMETRY_OR_COMPLETION" if geometry_changes else "LOCAL_CELL_RULE"


def response_grid(text):
    rows = text.strip().splitlines()
    if not rows or any(not ROW.fullmatch(line.strip()) for line in rows):
        raise ValueError("ARC reference must be one rectangular grid")
    return grid_key([[int(cell) for cell in (line.split() if len(line.split()) > 1 else line.strip())] for line in rows])


def prompt_grids(prompt):
    labels = list(LABEL.finditer(prompt))
    sections = [label[1].lower() for label in labels]
    if len(sections) < 5 or sections[:-1] != ["input", "output"] * (len(sections) // 2) or sections[-1] != "test input":
        raise ValueError("Unexpected transductive ARC prompt sections")
    grids = []
    for index, label in enumerate(labels):
        stop = labels[index + 1].start() if index + 1 < len(labels) else len(prompt)
        lines = iter(prompt[label.end():stop].lstrip("\n\r \t").splitlines())
        values = []
        for line in lines:
            if not ROW.fullmatch(line.strip()):
                break
            values.append(line)
        grids.append(response_grid("\n".join(values)))
    return list(zip(grids[:-1:2], grids[1:-1:2], strict=True)), grids[-1]


def inventory(root, output=None):
    path = root / "p1/tf188-seeds/manifests/arc-agi-2/seeds-v2.json"
    selected = {row["seed_id"]: row for row in qualified_seed_rows(path, FAMILY)}
    qualification = read(path)["qualification"]
    archive = StoragePath(qualification["eval_decontamination_receipt"]).parent
    lexical = StoragePath(qualification["l1_decontamination_receipt"]).parent
    eligible = source_screen_hashes(root / "t6/writer-references-v1", [(lexical, archive)])
    rows = {
        row["source_row"]: row
        for row in read(archive / "seed-screen-input.json")
        if row["source_id"] == SOURCE
    }
    pins = {(row["source_uri"], row["source_sha256"]) for row in rows.values()}
    ((uri, digest),) = pins
    fs, key = filesystem_for(uri)
    with fs.open(key, "rb", cache_type="none") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("ARC source differs from the qualified archive pin")
    counts = Counter()
    certificates = []
    for position, task in enumerate(islice(task_rows(uri, full_task=True), max(rows) + 1)):
        if position not in rows:
            continue
        row = rows[position]
        if task["id"] != row["task_id"]:
            raise ValueError("ARC source row differs from its archived identity")
        grader = verifyit_spec(VerifyitGrader.model_validate(task["grader"]))
        if not isinstance(grader, ExactSpec) or len(grader.expected) != 1:
            raise ValueError("Archived response has no unique native grid")
        try:
            examples, puzzle = prompt_grids(prompt_text(task))
        except ValueError:
            counts["prompt_parse_decline"] += 1
            continue
        try:
            answer = response_grid(grader.expected[0])
        except ValueError:
            counts["reference_parse_decline"] += 1
            continue
        if row["seed_id"] in selected:
            v2 = json.loads(selected[row["seed_id"]]["text"])
            raw_examples = [(grid_key(example["input"]), grid_key(example["output"])) for example in v2["train"]]
            counts["v2_exact" if (examples, puzzle, answer) == (raw_examples, grid_key(v2["test"]), grid_key(v2["answer"])) else "v2_mismatch"] += 1
            continue
        screened_sha = sha256(row["text"].encode()).hexdigest()
        if screened_sha not in eligible:
            counts["screen_decline"] += 1
            continue
        witnesses = list(predictions(examples, puzzle))
        if {value for value, _ in witnesses} != {answer}:
            counts["no_unique_witness"] += 1
            continue
        counts["candidate"] += 1
        if output is not None:
            structured = json.dumps({
                "train": [{"input": before, "output": after} for before, after in examples],
                "test": puzzle,
                "answer": answer,
            }, sort_keys=True)
            certificates.append({
                **row,
                "text": structured,
                "text_sha256": sha256(structured.encode()).hexdigest(),
                "screened_source_sha256": screened_sha,
                "rule": rule_class(witnesses[0][1]),
                "witnesses": [witness for _, witness in witnesses],
            })
    if output is not None:
        reserve = output / "qualified-seeds.json"
        if not certificates:
            raise ValueError("No independent ARC archive row has a certified output")
        manifest = {
            "qualification": {
                **qualification,
                "category_quotas": Counter(row["category"] for row in certificates),
                "certified_reserve": {
                    "original_manifest": str(path),
                    "original_manifest_sha256": next(iter(selected.values()))["seed_qualification"]["sha256"],
                },
            },
            "rows": certificates,
        }
        if reserve.exists() and read(reserve) != manifest:
            raise ValueError("Cannot replace a certified ARC reserve")
        write(reserve, manifest)
        verified = qualified_seed_rows(reserve, FAMILY)
        print("P1_ARC_ARCHIVE_CERTIFIED", len(verified), verified[0]["seed_qualification"]["sha256"], flush=True)
    print("P1_ARC_ARCHIVE_NATIVE_INVENTORY", len(rows), dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("--emit", type=StoragePath)
    args = parser.parse_args()
    inventory(args.root, args.emit)
