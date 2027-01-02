# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recover LongBench excerpts covered by an exact licensed source screen."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from p1_1425_digest_roster import roster_workpiece
from p1_decon import read, write
from p1_document_registry import document_assignments
from p1_modern_documents import longbench_reserve_rows
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_seeds import qualified_seed_rows
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE
from taskforge.stages.quality import visible_text

FAMILY = "longbench-v2"
DOCUMENT_FAMILIES = frozenset({"longbench-v2", "facts-grounding-v2", "mrcr"})


def reserved_documents(pilot, digest):
    payload = (pilot / "accepted-rosters" / f"{digest}.json").read_bytes()
    roster = json.loads(payload)
    if sha256(payload).hexdigest() != digest or roster["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("The document reserve must identify the approved pilot roster")
    for row in roster["items"]:
        if row["family"] not in DOCUMENT_FAMILIES:
            continue
        path = roster_workpiece(pilot, row["workpiece"])
        piece = WORKPIECE.validate_json(path.read_bytes())
        if piece.submission is None or piece.submission.digest != row["final_digest"]:
            raise ValueError("A reserved document differs from the pilot roster")
        yield {
            "source_url": f"reserved-pilot:{row['final_digest']}",
            "text": "\n".join(value for _, value in visible_text(piece.submission.task)),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("roster_sha256")
    parser.add_argument("--output", type=StoragePath)
    parser.add_argument("--reserved-facts", type=StoragePath, action="append", default=[])
    parser.add_argument("--reserved-longbench", type=StoragePath, action="append", default=[])
    parser.add_argument("--screen", nargs=2, type=StoragePath, action="append", default=[], metavar=("L1", "L2"))
    args = parser.parse_args()
    base = args.root / "p1/tf188-seeds/manifests"
    source = base / FAMILY / "seeds.json"
    original = qualified_seed_rows(source, FAMILY)
    existing_facts = qualified_seed_rows(base / "facts-grounding-v2/seeds.json", "facts-grounding-v2")
    for manifest in args.reserved_facts:
        existing_facts.extend(qualified_seed_rows(manifest, "facts-grounding-v2"))
    qualification = read(source)["qualification"]
    lexical = StoragePath(qualification["l1_decontamination_receipt"]).parent
    comparison = StoragePath(qualification["doc_strata_l2_receipt"]).parent
    references = args.root / "t6/writer-references-v1"
    screens = args.screen or [(lexical, comparison)]
    rows = longbench_reserve_rows(original, screens, references)
    reserved = [
        *original,
        *existing_facts,
        *(row for manifest in args.reserved_longbench for row in qualified_seed_rows(manifest, FAMILY)),
        *reserved_documents(args.root / "p1/fresh-v11", args.roster_sha256),
    ]
    selected = document_assignments({FAMILY: rows}, reserved).get(FAMILY, [])
    print("P1_LONGBENCH_RESERVE_INVENTORY", len(rows), len(selected), len(reserved), flush=True)
    if not args.output or not selected:
        return
    quota = dict(Counter(row["category"] for row in selected))
    write(args.output, {
        "qualification": {
            **qualification,
            "category_quotas": quota,
            "refill_document_registry": {
                "roster_sha256": args.roster_sha256,
                "source_manifest_sha256": sha256(source.read_bytes()).hexdigest(),
                "screens": [{"l1": str(l1), "l2": str(l2)} for l1, l2 in screens],
                "reference_catalog_sha256": sha256((references / "_manifest.json").read_bytes()).hexdigest(),
                "reserved_facts_manifests": [str(manifest) for manifest in args.reserved_facts],
                "reserved_longbench_manifests": [str(manifest) for manifest in args.reserved_longbench],
            },
        },
        "rows": selected,
    })
    checked = qualified_seed_rows(args.output, FAMILY)
    print("P1_LONGBENCH_RESERVE_SEALED", len(checked), checked[0]["seed_qualification"]["sha256"], flush=True)


if __name__ == "__main__":
    main()
