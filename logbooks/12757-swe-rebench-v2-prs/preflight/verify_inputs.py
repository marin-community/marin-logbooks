# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate dispatch inputs and compare the classifier against archived evidence."""

import argparse
import resource
from collections import Counter

import decision
from common import ROOT, manifest, read
from native import catalog, checked_task


def verify():
    assert {r["instance_id"] for r in manifest()["sample"]} == set(catalog()) | {
        r["key"] for r in read(ROOT / "holds.json")
    }
    for row in catalog().values():
        task = checked_task(row)
        assert task.labels["upstream_id"] == row["key"]
    print(
        "verified input hashes, IDs and resources",
        len(catalog()),
        "peak KiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def compare_prior():
    archive = ROOT.parent / "shared-runner-dec16" / "validation-20261217"
    result = Counter()
    # Compare the new checks on named evidence against unchanged archived outputs.
    for r in read(ROOT.parent / "shared-runner-dec16" / "converted.json"):
        key = r["key"]
        previous = ROOT.parent / "atlas-sample"
        decision.ROOT = previous if (previous / "rows" / (key + ".json")).is_file() else ROOT.parent / "exact-a-pilot"
        for name in ["reference", "unchanged"]:
            out = archive / key / name
            if not (out / "receipt.json").exists():
                continue
            rec = read(out / "receipt.json")
            if not rec.get("cutoff") or not rec.get("closed"):
                continue
            verdict = decision.classify(out, rec, archive / key / "reference")
            result[(name, verdict == rec["status"])] += 1
            if verdict != rec["status"]:
                print("different", key, name, rec["status"], verdict)
    print("historical classifier check", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--compare-prior", action="store_true", help="Compare local December 17 pilot receipts.")
    args = cli.parse_args()
    verify()
    if args.compare_prior:
        compare_prior()
