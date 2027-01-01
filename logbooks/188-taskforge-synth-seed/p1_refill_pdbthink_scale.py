# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fill the remaining structural slots on the BATCH runtime using screened reserve inputs."""

import argparse

from p1_direct_materialization import publish_acceptances, run_materialization
from p1_rno_native_remaining import archived_receipts
from p1_screened_status import effective_slots
from rigging.filesystem.storage_path import StoragePath

FAMILY = "pdbthink"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("runtime")
    parser.add_argument("wave")
    parser.add_argument("--writer-wave", help="Reuse the screened writer receipt from this wave")
    args = parser.parse_args()
    pilot = args.root / "p1/fresh-v11"
    base = pilot / "direct-materialization" / FAMILY
    output = base / f"screened-refill-{args.wave}"
    writer_wave = args.writer_wave or args.wave
    if (output / "receipt.json").exists():
        raise ValueError("A replay requires a fresh structural refill wave")
    previous = list(archived_receipts(base))
    measured = [
        (path, report) for path, report in previous
        if report.get("family") == FAMILY and report.get("accepted")
        and ("canary" in path.parent.name or report.get("mode") == "canary")
        and all("original_status" in row for row in report["items"])
    ]
    if not measured:
        raise ValueError("The structural reserve requires a measured native canary")
    canary, history = max(measured, key=lambda result: result[1]["runtime"] == args.runtime)
    occupied = frozenset(key for key, row in effective_slots(pilot / "chat").items() if row.get("final_digest"))
    tried = frozenset(
        item["proposal"] for _, report in previous
        for item in (*report.get("items", ()), *report.get("retained_canary", ())) if "proposal" in item
    )
    run_materialization(
        args.root, output, args.runtime, FAMILY, canary_receipt=canary, canary_runtime=history["runtime"],
        spare_slots=2, excluded_slots=occupied, attempted_proposals=tried,
        structure_refill_receipt=base / f"screened-refill-writer-{writer_wave}" / "receipt.json",
    )
    count = publish_acceptances(pilot, output / "receipt.json", args.runtime)
    print("P1_PDBTHINK_REFILL_PUBLISHED", count, flush=True)


if __name__ == "__main__":
    main()
