# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure document overlaps in a digest-bound pilot roster."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from p1_1425_digest_roster import roster_workpiece
from p1_document_registry import document_fingerprint, shares_document
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE
from taskforge.stages.quality import visible_text

DOCUMENT_FAMILIES = frozenset({"facts-grounding-v2", "longbench-v2", "mrcr"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=StoragePath)
    parser.add_argument("sha256")
    args = parser.parse_args()
    contents = (args.pilot / "accepted-rosters" / f"{args.sha256}.json").read_bytes()
    data = json.loads(contents)
    if sha256(contents).hexdigest() != args.sha256 or data["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("The document audit requires a digest-bound P1 roster")
    checked = []
    overlaps = Counter()
    for row in data["items"]:
        if row["family"] not in DOCUMENT_FAMILIES:
            continue
        piece = WORKPIECE.validate_json(roster_workpiece(args.pilot, row["workpiece"]).read_bytes())
        if piece.submission is None or piece.submission.digest != row["final_digest"]:
            raise ValueError("A document checkpoint differs from its frozen roster digest")
        text = "\n".join(value for _, value in visible_text(piece.submission.task))
        fingerprint = document_fingerprint(text)
        if not fingerprint.shingles:
            raise ValueError("Accepted document task has no visible context")
        for prior, prior_fingerprint in checked:
            if shares_document(fingerprint, prior_fingerprint):
                pair = "/".join(sorted((prior["family"], row["family"])))
                overlaps[pair] += 1
                print("P1_DOCUMENT_OVERLAP", pair, prior["final_digest"], row["final_digest"], flush=True)
        checked.append((row, fingerprint))
    print("P1_DOCUMENT_ROSTER_AUDIT", json.dumps({
        "roster_sha256": args.sha256,
        "checked": dict(Counter(row["family"] for row, _ in checked)),
        "overlaps": overlaps,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
