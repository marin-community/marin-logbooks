# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage a further source-screened structural canary without reusing deposited structures."""
import json
import sys
from collections import Counter
from hashlib import sha256

from pdbthink_briefs import STRUCTURE_FILENAME, screened_windows, structure_records
from p1_decon import read, write
from p1_pdbthink_verified import verified_record
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_source_recovery import screened_manifest
from p1_seed_l1 import seal_from_source_screens, source_screen_hashes
from p1_seeds import qualified_seed_rows
from p1_specialized import REFERENCES, render_proposals
from rigging.filesystem.storage_path import StoragePath

FAMILY = "pdbthink"
TARGET = 12
ANSWER_CAP = 2

def main():
    root, manifest, lexical, comparison, output = map(StoragePath, sys.argv[1:6])
    expected = sys.argv[6]
    audit = root / "p1/human-audit"
    packet = (audit / "review-bundle-v11.json").read_bytes()
    if sha256(packet).hexdigest() != FINAL_PACKET_SHA:
        raise ValueError("PDBThink structural refill requires the approved V11 packet")
    existing, primary = screened_manifest(
        root, FAMILY, json.loads(packet), read(audit / "review-unblinding-key-v11.json")
    )
    staged = {record["seed_id"] for record in (*primary, *read(existing)["reserve"])}
    rows = qualified_seed_rows(manifest, FAMILY)
    if any(record["seed_qualification"]["sha256"] != expected for record in rows):
        raise ValueError("PDBThink seed manifest differs from the recorded screening digest")
    used_accessions = {record["structure_id"] for record in rows if record["seed_id"] in staged}
    screens = [(lexical, comparison)]
    eligible = source_screen_hashes(REFERENCES, screens)
    candidates = [
        row for row in screened_windows(rows, eligible)
        if row["seed_id"] not in staged and row["structure_id"] not in used_accessions
    ]
    counts, answers, records = Counter(), Counter({1: ANSWER_CAP}), []
    for source in structure_records(candidates):
        category, accession = source["capability_category"], source["structure_id"]
        if counts[category] >= TARGET // 3 or accession in used_accessions:
            continue
        cif = source["staged_files"][f"seed/{STRUCTURE_FILENAME}"]
        record = verified_record(source, cif, answers, ANSWER_CAP)
        if record is None:
            continue
        records.append(record)
        counts[category] += 1
        used_accessions.add(accession)
        if len(records) == TARGET:
            break
    print("P1_PDB_REFILL_STRUCTURES", json.dumps({
        "candidates": len(candidates), "staged": len(records), "by_category": counts,
    }, sort_keys=True), flush=True)
    if len(counts) != 3:
        raise ValueError("The additional canary requires a checked structure in each capability")
    render_proposals(
        FAMILY, records, "Use the pinned mmCIF query and recompute the exact structural reference.", output=output
    )
    seal_from_source_screens(FAMILY, output / FAMILY, REFERENCES, screens, primary_count=len(records))
    rendered_manifest = output / FAMILY / "sample.json"
    write(output / "receipt.json", {
        "packet_sha256": FINAL_PACKET_SHA, "qualified_seed_manifest_sha256": expected,
        "sample_sha256": sha256(rendered_manifest.read_bytes()).hexdigest(), "sample": str(rendered_manifest),
        "staged": len(records), "by_category": counts,
    })

if __name__ == "__main__":
    main()
