# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draw additional coding seeds from the pinned, previously censused population."""

import argparse
import asyncio
import json
from collections import Counter
from hashlib import file_digest, sha256
from heapq import nsmallest

from allowlist import prompt_text, task_rows
from decon_variants import retrieval
from finestore.rl.licenses import LicenseVerdict, license_verdict
from marin.datakit.decon_keys import text_stream
from p1_decon import compare, prepare_pairs, project_screened, read, write
from p1_document_registry import CONTACT_EMAIL
from p1_livecodebench_native import UNSUPPORTED_STATEMENT
from p1_seed_capacity import near_duplicates
from p1_seed_l1 import source_screen_hashes
from p1_seeds import qualified_seed_rows
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath

FAMILY = "livecodebench"
SOURCE_LICENSES = {
    "CodeParrot:apps": "mit",
    "PRIME-RL:eurus2_code": "mit",
    "TaskTrove:DCAgent__code-contests-noblock": "apache-2.0",
    "TaskTrove:laion__codeforces-v3": "cc-by-4.0",
}


def source_rows(entry, evidence, excluded):
    uri = entry["final_tasks_uri"]
    digest = entry["final_tasks_sha256"]
    fs, key = filesystem_for(uri)
    with fs.open(key, "rb", cache_type="none") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("The pinned Atlas coding artifact changed")
    source = entry["id"]
    for index, task in enumerate(task_rows(uri)):
        prompt = prompt_text(task)[:10000]
        if len(prompt) < 40 or UNSUPPORTED_STATEMENT.search(prompt) or CONTACT_EMAIL.search(prompt):
            continue
        normalized = text_stream(prompt)
        if len(normalized) < 30:
            continue
        seed_id = sha256(normalized.encode()).hexdigest()
        if seed_id in excluded:
            continue
        excluded.add(seed_id)
        yield {
            **evidence,
            "id": f"{FAMILY}/{seed_id}",
            "family": FAMILY,
            "seed_id": seed_id,
            "category": source,
            "source_id": source,
            "source_uri": uri,
            "source_row": index,
            "source_sha256": digest,
            "task_id": str(task.get("id") or index),
            "title": f"{FAMILY} seed from {source} ({index})",
            "text": prompt,
            "repair": False,
        }


def prepare(manifest, atlas, output, references, per_source, *, source_ids, reserved_draws):
    original = qualified_seed_rows(manifest, FAMILY)
    qualification = read(manifest)["qualification"]
    archive = StoragePath(qualification["eval_decontamination_receipt"]).parent
    archived = read(archive / "seed-screen-input.json")
    evidence = {row["source_id"]: row for row in archived}
    prior_rows = list(archived)
    reserved = {}
    for draw in reserved_draws:
        path = draw / "seed-screen-input.json"
        payload = path.read_bytes()
        rows = json.loads(payload)
        if not rows or any(row["family"] != FAMILY or not row["seed_id"] for row in rows):
            raise ValueError("A prior coding draw lacks its screened source identities")
        prior_rows.extend(rows)
        reserved[str(path)] = sha256(payload).hexdigest()
    excluded = {row["seed_id"] for row in (*original, *prior_rows)}
    selected = []
    sources = {row["id"]: row for row in read(atlas)["sources"]}
    for source in source_ids:
        license_id = SOURCE_LICENSES[source]
        entry = sources[source]
        prior = evidence[source]
        if (
            entry["status"] != "Available"
            or not entry["final_tasks_sha256"]
            or entry["final_tasks_uri"] != prior["source_uri"]
            or prior["license"] != license_id
            or license_verdict((license_id,)) is not LicenseVerdict.ALLOWED
        ):
            raise ValueError(f"Unqualified source or changed Atlas pin for {source}")
        fields = ("source_url", "source_revision", "license", "license_receipt")
        selected.extend(nsmallest(
            per_source,
            source_rows(entry, {field: prior[field] for field in fields}, excluded),
            key=lambda row: sha256(("188-lcb-reserve:" + row["seed_id"]).encode()).digest(),
        ))
        print("P1_LIVE_CODE_RESERVE_SOURCE", source, len(selected), flush=True)
    if not selected:
        raise ValueError("The pinned Atlas draw yielded no fresh coding seeds")
    write(output / "seed-screen-input.json", selected)
    write(output / "source-draw.json", {
        "original_manifest_sha256": original[0]["seed_qualification"]["sha256"],
        "atlas_sha256": sha256(atlas.read_bytes()).hexdigest(),
        "categories": Counter(row["category"] for row in selected),
        "archive_and_draw_near_duplicate": near_duplicates([*prior_rows, *selected]),
        "reserved_draws": reserved,
    })
    retrieval(str(output), str(references), top_k=5)
    prepare_pairs(selected, read(output / "seed-retrieval-tfidf.json"), output, references)


def seal(manifest, output, projection, l1_shards, references):
    project_screened(output, projection, references, l1_shards, flat=True, seed_only=True)
    passed = source_screen_hashes(references, [(projection, projection)])
    rows = []
    for row in read(projection / "seed-screen-input.json"):
        digest = sha256(row["text"].encode()).hexdigest()
        if digest in passed:
            rows.append({**row, "text_sha256": digest, "l1_flag": False, "l2_verdict": "INDEPENDENT"})
    destination = projection / "qualified-seeds.json"
    write(destination, {
        "qualification": {
            **read(manifest)["qualification"],
            "category_quotas": Counter(row["category"] for row in rows),
            "screened_reserve": read(output / "source-draw.json"),
            "l1_decontamination_receipt": str(projection / "seed-decon-encoder-cpu.json"),
            "eval_decontamination_receipt": str(projection / "l2-receipt.json"),
        },
        "rows": rows,
    })
    kept = qualified_seed_rows(destination, FAMILY)
    print("P1_LIVE_CODE_RESERVE_SEAL", len(kept), kept[0]["seed_qualification"]["sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "l2", "seal"))
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--atlas", type=StoragePath)
    parser.add_argument("--per-source", type=int, default=24)
    parser.add_argument("--source", choices=SOURCE_LICENSES, action="append")
    parser.add_argument("--reserve-draw", type=StoragePath, action="append", default=[])
    parser.add_argument("--projection", type=StoragePath)
    parser.add_argument("--l1-shards", type=int)
    args = parser.parse_args()
    references = args.root / "t6/writer-references-v1"
    manifest = args.root / "p1/tf188-seeds/manifests/livecodebench/seeds.json"
    if args.stage == "prepare":
        if args.atlas is None or args.per_source < 1:
            parser.error("Preparation requires the pinned Atlas index and a positive draw")
        prepare(
            manifest, args.atlas, args.output, references, args.per_source,
            source_ids=tuple(dict.fromkeys(args.source)) if args.source else tuple(SOURCE_LICENSES),
            reserved_draws=args.reserve_draw,
        )
    elif args.stage == "l2":
        asyncio.run(compare(
            args.output, args.output / "pair-receipts", hosted=True,
            verification_model="mistralai/mistral-medium-3-5",
        ))
    else:
        if args.projection is None or args.projection == args.output or not args.l1_shards:
            parser.error("Sealing needs a distinct projection path and the L1 replica count")
        seal(manifest, args.output, args.projection, args.l1_shards, references)


if __name__ == "__main__":
    main()
