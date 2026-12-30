# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record the exact submissions withdrawn after a blinded packet review."""

import argparse

from p1_decon import read, write
from rigging.filesystem.storage_path import StoragePath


def dispositions(index: dict, findings: list[str], *, skip_absent: bool = False) -> tuple[list[dict], list[str]]:
    rows = []
    absent = []
    for finding in findings:
        prefix, reason = finding.split("=", 1)
        matches = [blinded for blinded in index if blinded.startswith(prefix)]
        if len(prefix) < 8 or len(matches) > 1 or not reason.strip():
            raise ValueError(f"Disposition needs a unique blinded ID and reason: {prefix}")
        if not matches:
            if not skip_absent:
                raise ValueError(f"Disposition is absent from the pinned packet: {prefix}")
            absent.append(prefix)
            continue
        identifier = matches[0]
        entry = index[identifier]
        rows.append({
            "blinded_id": identifier,
            "final_digest": entry["final_digest"],
            "proposal": entry["proposal"],
            "reason": reason,
        })
    if len({row["proposal"] for row in rows}) != len(rows):
        raise ValueError("A proposal may only be withdrawn once per packet review")
    return rows, absent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p1", type=StoragePath)
    parser.add_argument("version", type=int)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("findings", nargs="+")
    parser.add_argument("--skip-absent", action="store_true")
    args = parser.parse_args()
    audit = args.p1 / "human-audit"
    index = read(audit / f"review-unblinding-key-v{args.version}.json")
    receipt = read(audit / f"review-bundle-v{args.version}-receipt.json")
    rows, absent = dispositions(index, args.findings, skip_absent=args.skip_absent)
    output = {"packet_sha256": receipt["sha256"], "withheld": rows, "absent_from_packet": absent}
    if args.output.exists() and read(args.output) != output:
        raise ValueError("Review dispositions are immutable")
    write(args.output, output)
    print("P1_REVIEW_DISPOSITIONS", len(rows), absent, str(args.output), flush=True)


if __name__ == "__main__":
    main()
