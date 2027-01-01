# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Screen a fresh IFBench draw from pinned, previously qualified Atlas sources."""

import argparse
import asyncio
import hashlib
from collections import Counter
from itertools import islice, zip_longest
from urllib.parse import urlsplit

from allowlist import Source, prompt_text, task_rows
from decon_variants import retrieval
from marin.datakit.decon_keys import text_stream
from overlap import ngrams
from p1_1405_dialogue_intake import OUT_OF_SCOPE
from p1_decon import compare, prepare_pairs, read, write
from p1_ifbench_direct import WORDS
from p1_seed_capacity import NEAR_DUPLICATE
from p1_seed_l1 import source_screen_hashes
from p1_seeds import qualified_seed_rows
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath

FAMILY = "ifbench"
SOURCE_REVIEW_LIMIT = 4096
DRAW_PER_SOURCE = 40


def verify_snapshot(source: Source) -> None:
    uri = urlsplit(source.final_tasks_uri)
    if not source.trainable or source.data_restriction != "open" or (
        uri.scheme, uri.netloc
    ) != ("s3", "marin-us-east-02a"):
        raise ValueError("IFBench source must be an open, trainable East-02a Atlas snapshot")
    fs, key = filesystem_for(source.final_tasks_uri)
    with fs.open(key, "rb", cache_type="none") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != source.final_tasks_sha256:
            raise ValueError("IFBench Atlas snapshot differs from its catalog pin")


def draw_rows(source, metadata, used_ids, used_texts, signatures):
    """Choose a fresh draw and bind each excerpt to the already qualified source terms."""
    if metadata["source_uri"] != source.final_tasks_uri:
        raise ValueError("Atlas URI differs from the IFBench source qualification")
    chosen = []
    for row, task in enumerate(islice(task_rows(source.final_tasks_uri), SOURCE_REVIEW_LIMIT)):
        text = prompt_text(task).strip()
        normalized = text_stream(text)
        task_id = task.get("id")
        if (
            not isinstance(task_id, str) or (source.id, task_id) in used_ids or normalized in used_texts
            or len(set(WORDS.findall(text.lower()))) < 8 or OUT_OF_SCOPE.search(text)
        ):
            continue
        shingles = set(ngrams(text))
        if not shingles or any(
            len(shingles & other) >= NEAR_DUPLICATE * len(shingles | other) for other in signatures
        ):
            continue
        digest = hashlib.sha256(text.encode()).hexdigest()
        identity = hashlib.sha256(f"{source.id}:{source.dataset_revision}:{task_id}".encode()).hexdigest()
        chosen.append({
            **{key: metadata[key] for key in ("source_id", "source_uri", "source_url", "source_revision", "license",
                                              "license_receipt", "category")},
            "atlas_dataset_revision": source.dataset_revision, "atlas_snapshot_sha256": source.final_tasks_sha256,
            "id": identity, "seed_id": identity, "task_id": task_id, "source_row": row,
            "family": FAMILY, "repair": False, "repository": None,
            "title": "Instruction following source prompt", "text": text, "text_sha256": digest,
        })
        signatures.append(shingles)
        used_texts.add(normalized)
        used_ids.add((source.id, task_id))
        if len(chosen) == DRAW_PER_SOURCE:
            break
    return chosen


def prepare(root, original, original_rows, output, catalog, prior_draws):
    comparison = StoragePath(original["qualification"]["eval_decontamination_receipt"]).parent
    archived = read(comparison / "seed-screen-input.json")
    for prior in prior_draws:
        rows = read(prior / "seed-screen-input.json")
        if not rows or any(row["family"] != FAMILY for row in rows):
            raise ValueError("The prior draw must be a nonempty IFBench screening input")
        archived.extend(rows)
    used = {text_stream(row["text"]) for row in archived}
    ids = {(row["source_id"], row["task_id"]) for row in archived}
    signatures = [set(ngrams(row["text"])) for row in archived]
    metadata = {row["source_id"]: row for row in original_rows}
    groups = []
    for entry in read(catalog):
        source = Source(**entry)
        if source.id not in metadata:
            raise ValueError("Atlas source has no existing IFBench license and provenance record")
        verify_snapshot(source)
        groups.append(draw_rows(source, metadata[source.id], ids, used, signatures))
    rows = [row for batch in zip_longest(*groups) for row in batch if row is not None]
    if not rows:
        raise ValueError("No fresh IFBench rows match the approved source contracts")
    write(output / "seed-screen-input.json", rows)
    references = root / "t6/writer-references-v1"
    counts = retrieval(str(output), str(references), top_k=5)
    print("P1_IFBENCH_NEW_INTAKE", len(rows), dict(Counter(row["source_id"] for row in rows)), counts, flush=True)


def screen_pairs(root, output, verification_model, source=None):
    references = root / "t6/writer-references-v1"
    source = source or output
    rows = read(source / "seed-screen-input.json")
    if source != output:
        index = output / "seed-screen-input.json"
        if index.exists() and read(index) != rows:
            raise ValueError("Calibration replay must screen the same input draw")
        write(index, rows)
    prepare_pairs(rows, read(source / "seed-retrieval-tfidf.json"), output, references)
    asyncio.run(compare(output, output / "pair-receipts", hosted=True, verification_model=verification_model))


def seal(root, original, output, lexical=None, earlier_comparisons=()):
    references = root / "t6/writer-references-v1"
    lexical = lexical or output
    rows = read(output / "seed-screen-input.json")
    eligible = source_screen_hashes(references, [(lexical, output)])
    previously_flagged = set()
    for comparison in earlier_comparisons:
        if read(comparison / "seed-screen-input.json") != rows:
            raise ValueError("Cannot carry over exclusions for a different seed draw")
        verdicts = read(comparison / "l2-verdicts.json")
        previously_flagged.update(
            key for key, value in verdicts.items() if value["verdict"] in {"REUSE", "VARIANT"}
        )
    independent = [
        row for row in rows if row["text_sha256"] in eligible and row["id"] not in previously_flagged
    ]
    manifest = output / "qualified-seeds.json"
    if not independent:
        raise ValueError("No IFBench seeds passed the complete source screen")
    quotas = Counter(row["category"] for row in independent)
    write(manifest, {
        "qualification": {
            **original["qualification"],
            "version": "p1-refill-1810",
            "category_quotas": quotas,
            "row_counts_per_category": quotas,
            "eval_decontamination_receipt": str(output / "l2-receipt.json"),
            "l1_decontamination_receipt": str(lexical / "seed-decon-encoder-cpu.json"),
            "l2_models": read(output / "l2-models.json"),
            "l2_verdicts_receipt": str(output / "l2-verdicts.json"),
            "l2_summary": read(output / "l2-receipt.json"),
            "earlier_verified_overlap": {
                "receipts": [str(comparison / "l2-verdicts.json") for comparison in earlier_comparisons],
                "excluded_seed_ids": sorted(previously_flagged),
            },
        },
        "rows": independent,
    })
    print("P1_IFBENCH_NEW_QUALIFIED", len(qualified_seed_rows(manifest, FAMILY)),
          hashlib.sha256(manifest.read_bytes()).hexdigest(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "prepare", "l2", "seal"))
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--catalog", type=StoragePath)
    parser.add_argument("--prior-draw", type=StoragePath, action="append", default=[])
    parser.add_argument("--l2-verification-model")
    parser.add_argument("--screen-input", type=StoragePath)
    parser.add_argument("--earlier-comparison", type=StoragePath, action="append", default=[])
    args = parser.parse_args()
    manifest = args.root / "p1/tf188-seeds/manifests/ifbench/seeds.json"
    original = read(manifest)
    if args.stage == "inspect":
        if not args.catalog:
            parser.error("Inspection needs a pinned catalog")
        rows = qualified_seed_rows(manifest, FAMILY)
        for entry in read(args.catalog):
            source = Source(**entry)
            records = [row for row in rows if row["source_id"] == source.id]
            print("P1_IFBENCH_SOURCE_PIN", source.id, len(records),
                  all(row["source_uri"] == source.final_tasks_uri for row in records),
                  all(row["source_revision"] == source.dataset_revision for row in records), flush=True)
    elif args.stage == "prepare":
        if not args.catalog or args.output.exists():
            parser.error("Preparation needs a pinned catalog and a new output")
        prepare(
            args.root, original, qualified_seed_rows(manifest, FAMILY), args.output, args.catalog, args.prior_draw
        )
    elif args.stage == "l2":
        screen_pairs(args.root, args.output, args.l2_verification_model, args.screen_input)
    else:
        seal(args.root, original, args.output, args.screen_input, args.earlier_comparison)


if __name__ == "__main__":
    main()
