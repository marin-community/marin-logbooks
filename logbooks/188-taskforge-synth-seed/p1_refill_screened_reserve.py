# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recover unused source rows covered by the original P1 qualification receipts."""

import argparse
from collections import Counter
from hashlib import sha256

from p1_decon import read, write
from p1_seed_l1 import source_screen_hashes
from p1_seeds import qualified_seed_rows
from rigging.filesystem.storage_path import StoragePath

MANIFESTS = {
    "frontierscience-olympiad": "seeds.json",
    "frontierscience-research": "seeds.json",
    "ifbench": "seeds.json",
    "livecodebench": "seeds.json",
    "physics-verified": "seeds-v2.json",
    "supergpqa-2500": "seeds.json",
}


def seal_reserve(root: StoragePath, family: str, output: StoragePath) -> None:
    source = root / "p1/tf188-seeds/manifests" / family / MANIFESTS[family]
    original = qualified_seed_rows(source, family)
    qualification = read(source)["qualification"]
    lexical = StoragePath(qualification["l1_decontamination_receipt"])
    comparison = StoragePath(qualification["eval_decontamination_receipt"])
    references = root / "t6/writer-references-v1"
    eligible = source_screen_hashes(references, [(lexical.parent, comparison.parent)])
    screened = read(comparison.parent / "seed-screen-input.json")
    archived_digests = {row["seed_id"]: sha256(row["text"].encode()).hexdigest() for row in screened}
    if len(archived_digests) != len(screened) or any(row["family"] != family for row in screened):
        raise ValueError("Archived screen rows must have distinct source IDs in the qualified family")
    used_ids = {row["seed_id"] for row in original}
    used_digests = {row["text_sha256"] for row in original}
    if not used_digests <= eligible or any(
        archived_digests.get(row["seed_id"]) != row["text_sha256"] for row in original
    ):
        raise ValueError("The archived shortlist does not cover the original clean seed manifest")
    rows = []
    for row in screened:
        digest = archived_digests[row["seed_id"]]
        if row["seed_id"] in used_ids or digest in used_digests or digest not in eligible:
            continue
        rows.append({**row, "text_sha256": digest, "l1_flag": False, "l2_verdict": "INDEPENDENT"})
        used_ids.add(row["seed_id"])
        used_digests.add(digest)
    if not rows:
        raise ValueError("No unused independent rows remain in the archived screen")
    manifest = output / "qualified-seeds.json"
    write(manifest, {
        "qualification": {
            **qualification,
            "category_quotas": Counter(row["category"] for row in rows),
            "screened_reserve": {
                "original_manifest_sha256": original[0]["seed_qualification"]["sha256"],
                "reference_catalog_sha256": sha256((references / "_manifest.json").read_bytes()).hexdigest(),
                "lexical_receipt_sha256": sha256(lexical.read_bytes()).hexdigest(),
                "comparison_receipt_sha256": sha256(comparison.read_bytes()).hexdigest(),
                "comparison_input_sha256": sha256((comparison.parent / "seed-screen-input.json").read_bytes()).hexdigest(),
                "comparison_verdict_sha256": sha256((comparison.parent / "l2-verdicts.json").read_bytes()).hexdigest(),
            },
        },
        "rows": rows,
    })
    verified = qualified_seed_rows(manifest, family)
    print("P1_SCREENED_RESERVE", family, len(screened), len(eligible), len(verified),
          verified[0]["seed_qualification"]["sha256"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("family", choices=tuple(MANIFESTS))
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    seal_reserve(args.root, args.family, args.output)


if __name__ == "__main__":
    main()
