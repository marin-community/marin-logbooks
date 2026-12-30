# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the same sealed L1 screen on a proposed seed corpus sample."""

import argparse
from hashlib import sha256

from p1_decon import CONTROL_COUNT, L1_RECEIPT, merge_l1, read, score_l1, write
from p1_specialized import TARGET, seal_proposals, seal_screened_proposals
from rigging.filesystem.storage_path import StoragePath


def screened_hashes(lexical: StoragePath, comparison: StoragePath, reference_counts: dict[str, int]) -> set[str]:
    """Read exact eligible contents from a completed source qualification screen."""
    l1_rows = read(lexical / "seed-screen-input.json")
    l1 = read(lexical / L1_RECEIPT)
    l1_text = {row["id"]: row["text"] for row in l1_rows}
    flags = set(l1["flagged_seed_ids"])
    l2_rows = read(comparison / "seed-screen-input.json")
    verdicts = read(comparison / "l2-verdicts.json")
    l2 = read(comparison / "l2-receipt.json")
    if (
        l1["references"] != reference_counts
        or sum(group["submitted"] for group in l1["families"].values()) != len(l1_text)
        or len(l1_text) != len(l1_rows)
        or not flags <= l1_text.keys()
        or len(l2_rows) != len(verdicts)
        or {row["id"] for row in l2_rows} != verdicts.keys()
        or any(l1_text.get(row["id"]) != row["text"] for row in l2_rows)
        or any(
            l2[name] != CONTROL_COUNT for name in ("known_positives", "screen_positive_hits", "verified_positive_hits")
        )
    ):
        raise ValueError("Incomplete source screen or changed reference catalog")
    return {
        sha256(row["text"].encode()).hexdigest()
        for row in l2_rows
        if row["id"] not in flags and verdicts[row["id"]]["verdict"] == "INDEPENDENT"
    }


def source_screen_hashes(references: StoragePath, screens: list[tuple[StoragePath, StoragePath]]) -> set[str]:
    """Return the independent content hashes covered by the pinned reference catalog."""
    manifest = references / "_manifest.json"
    reference_counts = {entry["name"]: entry["expected_records"] for entry in read(manifest)["benchmarks"]}
    return set().union(*(screened_hashes(lexical, comparison, reference_counts) for lexical, comparison in screens))


def seal_from_source_screens(
    family: str,
    output: StoragePath,
    references: StoragePath,
    screens: list[tuple[StoragePath, StoragePath]],
    *,
    primary_count: int = TARGET,
) -> None:
    """Seal rendered proposals only when their exact inputs were screened and independent."""
    samples = read(output / "rendered-sample.json")
    seeds = read(output / "seed-screen-input.json")
    eligible = source_screen_hashes(references, screens)
    expected = {sha256(seed["text"].encode()).hexdigest() for seed in seeds}
    if len(expected) != len(seeds) or not expected <= eligible:
        raise ValueError("The rendered writer inputs are not covered by the exact qualified source screens")
    write(
        output / "screening-reuse.json",
        {
            "reference_catalog_sha256": sha256((references / "_manifest.json").read_bytes()).hexdigest(),
            "screens": [{"l1": str(lexical), "l2": str(comparison)} for lexical, comparison in screens],
            "matched": len(expected),
            "text_sha256": sorted(expected),
        },
    )
    seal_proposals(family, output, samples, seeds, set(), primary_count=primary_count)
    print("P1_SPECIALIZED_REUSED_QUALIFIED_SCREENS", family, len(expected), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=StoragePath)
    parser.add_argument("references")
    parser.add_argument("--merge-shards", type=int)
    parser.add_argument("--reuse-screen", nargs=2, type=StoragePath, action="append", default=[], metavar=("L1", "L2"))
    parser.add_argument("--seal-family")
    parser.add_argument("--seal-count", type=int, default=TARGET, help="Primary cohort size after screening")
    args = parser.parse_args()
    if args.seal_count != TARGET and not args.seal_family:
        parser.error("A reduced seal count applies to a screened writer canary")
    if args.reuse_screen:
        if args.merge_shards is not None or not args.seal_family:
            parser.error("Source screen reuse requires a family and no shard merge")
        seal_from_source_screens(
            args.seal_family,
            args.sample,
            StoragePath(args.references),
            [(lexical, comparison) for lexical, comparison in args.reuse_screen],
            primary_count=args.seal_count,
        )
        return
    if args.seal_family and args.merge_shards is None:
        parser.error("--seal-family requires --merge-shards")
    if args.merge_shards is None:
        score_l1(args.sample, args.references, None)
    else:
        merge_l1(args.sample, args.references, args.merge_shards, None)
        if args.seal_family:
            seal_screened_proposals(
                args.seal_family, args.sample, StoragePath(args.references), primary_count=args.seal_count
            )


if __name__ == "__main__":
    main()
