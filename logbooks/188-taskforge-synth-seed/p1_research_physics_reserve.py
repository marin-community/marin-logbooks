# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draw new FrontierScience-Research excerpts from the existing licensed science census."""

import argparse
import asyncio
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import zip_longest

from decon_variants import reference_rows, retrieval
from p1_decon import compare, prepare_pairs, project_screened, read, write
from p1_document_registry import CONTACT_EMAIL, document_assignments
from p1_physics_seed_capacity import ARXIV, MIN_DOCUMENT_CHARS
from p1_seed_l1 import source_screen_hashes
from p1_seeds import qualified_seed_rows, seed_license_allowed
from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath

FAMILY = "frontierscience-research"
ARCHIVES = ("gpqa-diamond", FAMILY, "frontierscience-olympiad", "physics-verified")
SUBJECTS = ("physics.class-ph", "physics.flu-dyn", "physics.geo-ph", "physics.optics")
EXCLUDED = re.compile(
    r"\b(?:weapons?|military|munition|explosive|warhead|ballistic|pathogen|viral|"
    r"uranium|plutonium|cryptanaly\w*|cryptograph\w*|exploit|malware|medical|biomedical)\b",
    re.IGNORECASE,
)
EXCERPT_CHARS = 12_000
LICENSE_RECEIPT = "https://huggingface.co/datasets/common-pile/arxiv_papers_filtered"


def reserved_papers(root):
    seed_root = root / "p1/tf188-seeds/manifests"
    reservations = []
    for family in ARCHIVES:
        original = seed_root / family / ("seeds-v2.json" if family == "physics-verified" else "seeds.json")
        qualification = read(original)["qualification"]
        archive = StoragePath(qualification["eval_decontamination_receipt"]).parent / "seed-screen-input.json"
        reservations.extend(read(archive))
    return reservations


def physical_rows(shard, candidates, artifact):
    fs, key = url_to_fs(shard)
    with fs.open(key, "rb", cache_type="none") as stream:
        columns = ["source_id", "text"]
        for batch in pq.ParquetFile(stream).iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                candidate = candidates.get(row["source_id"])
                text = row["text"]
                if candidate is None or not text or len(text) < MIN_DOCUMENT_CHARS or EXCLUDED.search(text):
                    continue
                excerpt = CONTACT_EMAIL.sub("[contact removed]", text[:EXCERPT_CHARS].strip())
                checksum = sha256(excerpt.encode()).hexdigest()
                paper_id = row["source_id"]
                yield {
                    **candidate,
                    "id": checksum,
                    "seed_id": checksum,
                    "text": excerpt,
                    "text_sha256": checksum,
                    "license_receipt": LICENSE_RECEIPT,
                    "source_revision": f"033cf7f ({artifact})",
                    "source": "cp/arxiv_papers",
                    "family": FAMILY,
                    "category": "physics",
                    "domain": "physics",
                    "title": f"arXiv physics paper {paper_id}",
                    "repair": False,
                    "repository": None,
                }


def prepare(root, output, references, count, extra_draws):
    scope = root / "p1/seed-qualification/arxiv-scope-capacity-v1"
    source = read(scope / "receipt.json")
    artifact = source["document_artifact"]
    census = read(root / "p1/tf188-seeds/science-v1/capacity.json")
    if census["sources"]["cp/arxiv_papers"] != artifact:
        raise ValueError("The physics catalog and qualified science census differ")
    catalog = read(scope / "physics-ids.json")
    if len(catalog) != source["physics_scope_distinct"]:
        raise ValueError("The physics catalog count disagrees with its receipt")
    reference_manifest = read(references / "_manifest.json")
    if reference_manifest["status"] != "complete":
        raise ValueError("Research seed screening requires the complete reference catalog")
    reserved = reserved_papers(root)
    reserved_digests = {}
    for draw in extra_draws:
        path = draw / "seed-screen-input.json"
        payload = path.read_bytes()
        records = json.loads(payload)
        if not records or any(row["family"] != FAMILY or not row["paper_id"] for row in records):
            raise ValueError("A reserved Research draw lacks its paper identities")
        reserved_digests[str(path)] = sha256(payload).hexdigest()
        reserved.extend(records)
    excluded_ids = {str(row.get("paper_id", "")).casefold() for row in reserved}
    excluded_ids.update(
        paper.casefold()
        for entry in reference_manifest["benchmarks"]
        for row in reference_rows(references, entry)
        for paper in ARXIV.findall(row["text"])
    )
    sources = defaultdict(dict)
    for row in catalog:
        if row["primary_category"] in SUBJECTS and row["paper_id"].casefold() not in excluded_ids:
            sources[row["source_shard"]][row["paper_id"]] = row
    excerpts = defaultdict(list)
    target = count // len(SUBJECTS)
    for shard in sorted(sources, key=lambda path: sha256(path.encode()).digest()):
        for row in physical_rows(shard, sources[shard], artifact):
            category = excerpts[row["primary_category"]]
            if len(category) < target * 4 and seed_license_allowed(FAMILY, row):
                category.append(row)
        print("P1_RESEARCH_RESERVE_SCAN", {kind: len(rows) for kind, rows in excerpts.items()}, flush=True)
        if all(len(excerpts[kind]) >= target * 3 for kind in SUBJECTS):
            break
    order = [
        row for group in zip_longest(*(excerpts[kind] for kind in SUBJECTS))
        for row in group if row is not None
    ]
    assigned = document_assignments(
        {FAMILY: order},
        [{"text": row["text"], "source_url": row["source_url"]} for row in reserved if row.get("source_url")],
    ).get(FAMILY, [])
    counts = Counter()
    selected = []
    for row in assigned:
        kind = row["primary_category"]
        if counts[kind] < target:
            selected.append(row)
            counts[kind] += 1
    if len(selected) != count:
        raise ValueError(f"Could not fill the licensed research source draw: {dict(counts)}")
    write(output / "seed-screen-input.json", selected)
    write(output / "source-draw.json", {
        "source_receipt": str(scope / "receipt.json"),
        "source_shards": sorted({row["source_shard"] for row in selected}),
        "rows_by_subject": counts,
        "reserved_archived_rows": len(reserved),
        "reserved_draws": reserved_digests,
        "excluded_paper_ids": len(excluded_ids),
        "reference_catalog_sha256": sha256((references / "_manifest.json").read_bytes()).hexdigest(),
    })
    retrieval(str(output), str(references), top_k=5)
    prepare_pairs(selected, read(output / "seed-retrieval-tfidf.json"), output, references)
    print("P1_RESEARCH_RESERVE_DRAW", len(selected), dict(counts), flush=True)


def seal(root, output, references, *, partial_output=None, l1_shards=None):
    source_draw = read(output / "source-draw.json")
    if partial_output is not None:
        project_screened(output, partial_output, references, l1_shards, flat=True, seed_only=True)
        output = partial_output
        source_draw["projection"] = read(output / "projection.json")
    eligible = source_screen_hashes(references, [(output, output)])
    selected = [
        row for row in read(output / "seed-screen-input.json")
        if row["text_sha256"] in eligible and not CONTACT_EMAIL.search(row["text"])
    ]
    if not selected:
        raise ValueError("Research seed screening retained no independent extracts")
    original = root / f"p1/tf188-seeds/manifests/{FAMILY}/seeds.json"
    original_rows = qualified_seed_rows(original, FAMILY)
    manifest = output / "qualified-seeds.json"
    write(manifest, {
        "qualification": {
            **read(original)["qualification"],
            "original_manifest_sha256": original_rows[0]["seed_qualification"]["sha256"],
            "category_quotas": Counter(row["category"] for row in selected),
            "l1_decontamination_receipt": str(output / "seed-decon-encoder-cpu.json"),
            "eval_decontamination_receipt": str(output / "l2-receipt.json"),
            "source_draw": source_draw,
            "l2_models": read(output / "l2-models.json"),
        },
        "rows": selected,
    })
    rows = qualified_seed_rows(manifest, FAMILY)
    print(
        "P1_RESEARCH_RESERVE_SEALED", len(rows), rows[0]["seed_qualification"]["sha256"],
        "withheld_contact", len(eligible) - len(rows), flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "l2", "seal"))
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--partial-output", type=StoragePath)
    parser.add_argument("--l1-shards", type=int)
    parser.add_argument("--reserve-draw", action="append", type=StoragePath, default=[])
    args = parser.parse_args()
    if args.count < len(SUBJECTS) or args.count % len(SUBJECTS):
        parser.error("The draw must allocate the same positive count to each physics subject")
    if args.partial_output is not None and (
        args.stage != "seal" or args.partial_output == args.output or args.l1_shards is None or args.l1_shards < 2
    ):
        parser.error("A partial seal needs a separate output and the L1 replica count")
    references = args.root / "t6/writer-references-v1"
    if args.stage == "prepare":
        prepare(args.root, args.output, references, args.count, args.reserve_draw)
    elif args.stage == "l2":
        asyncio.run(compare(
            args.output, args.output / "pair-receipts", hosted=True,
            verification_model="mistralai/mistral-medium-3-5",
        ))
    else:
        seal(
            args.root, args.output, references,
            partial_output=args.partial_output, l1_shards=args.l1_shards,
        )


if __name__ == "__main__":
    main()
