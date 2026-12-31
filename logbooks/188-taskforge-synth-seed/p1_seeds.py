# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Consume revision-pinned, license-checked P1 seed selections."""

import json
from collections import Counter
from hashlib import sha256
from urllib.parse import urlsplit

from finestore.rl.licenses import DATA_LICENSES, LicenseVerdict, license_verdict
from p1_document_registry import licensed_deno_document, licensed_govinfo_document, licensed_official_facts_document
from rigging.filesystem.storage_path import StoragePath
from taskforge.cohort_quality import MIN_SEED_CAPACITY, Axis, FamilyPolicy, SeedAssignment, SeedPoolEvidence
from taskforge.model.proposal import parse

ROOT = StoragePath("s3://marin-us-east-02a/marin/users/benfeuer/taskforge-188")
REPAIR_OUTPUT = ROOT / "p1/chat-repair-seeds-v1"
DUPLICATE_SAMPLE = 1000
FACTS_SEED_LICENSES = DATA_LICENSES | {"apache-2.0", "cc0-1.0", "mit"}


def minimum_capacity(family: str) -> int | None:
    # COORD-0805 authorizes use of the audited ARC inventory after qualification.
    return None if family == "arc-agi-2" else MIN_SEED_CAPACITY


def seed_license_allowed(family: str, row: dict) -> bool:
    """Apply the FACTS seed terms and verify declared public-domain provenance."""
    if licensed_govinfo_document(row):
        return True
    if family == "facts-grounding-v2":
        if urlsplit(row["source_url"]).hostname == "docs.deno.com":
            return licensed_deno_document(row)
        return row["license"].strip().lower() in FACTS_SEED_LICENSES or licensed_official_facts_document(row)
    return license_verdict((row["license"],)) is LicenseVerdict.ALLOWED


def qualified_seed_rows(manifest: StoragePath, family: str) -> list[dict]:
    """Read selected seeds and verify their family qualification."""
    raw_manifest = manifest.read_bytes()
    document = json.loads(raw_manifest)
    receipt = document["qualification"]
    minimum = minimum_capacity(family)
    if (
        receipt["family"] != family
        or (minimum is not None and receipt["distinct_eligible_seeds"] < minimum)
        or receipt["distinct_eligible_seeds"] < receipt["near_duplicate"]["measured"]
        or receipt["near_duplicate"]["measured"] < DUPLICATE_SAMPLE
        or not receipt["eval_decontamination_receipt"]
    ):
        raise ValueError(f"Incomplete seed qualification for {family}")
    rows = document["rows"]
    identities = set()
    scopes = Counter()
    for row in rows:
        identity = row["seed_id"]
        if identity in identities or not row["source_url"] or not row["source_revision"] or not row["license_receipt"]:
            raise ValueError(f"Missing or duplicate document provenance for {family}")
        if not seed_license_allowed(family, row):
            raise ValueError(f"Seed license is not admissible for {family}: {identity}")
        if sha256(row["text"].encode()).hexdigest() != row["text_sha256"]:
            raise ValueError(f"Seed content changed for {family}: {identity}")
        if row["category"] not in receipt["category_quotas"]:
            raise ValueError(f"Seed lacks a quota stratum for {family}: {identity}")
        identities.add(identity)
        scopes[row["category"]] += 1
    if scopes != Counter(receipt["category_quotas"]):
        raise ValueError(f"Selected seeds do not match the recorded family quotas for {family}")
    qualification = {"manifest": str(manifest), "sha256": sha256(raw_manifest).hexdigest()}
    return [{**row, "seed_qualification": qualification} for row in rows]


def authoring_record(row: dict) -> dict:
    """Carry the source evidence and screening text into a private proposal packet."""
    return {
        "ref": row["source_url"],
        "source_revision": row["source_revision"],
        "seed_id": row["seed_id"],
        "title": row["title"],
        "license": row["license"],
        "license_receipt": row["license_receipt"],
        "category": row["category"],
        "template_key": row.get("template_key", ""),
        "sft_overlap": row.get("sft_overlap"),
        "seed_qualification": row["seed_qualification"],
        "screen": row["text"],
    }


def family_quality_inputs(family: str, sample: list[dict]) -> FamilyPolicy:
    """Bind the accepted proposal manifest to the qualified seed pool and its sampled overlap receipt."""
    qualifications = {(row["seed_qualification"]["manifest"], row["seed_qualification"]["sha256"]) for row in sample}
    if len(qualifications) != 1:
        raise ValueError(f"Expected one pinned seed qualification for {family}")
    ((uri, expected_digest),) = qualifications
    manifest_path = StoragePath(uri)
    raw = manifest_path.read_bytes()
    if sha256(raw).hexdigest() != expected_digest:
        raise ValueError(f"Seed qualification changed for {family}")
    receipt = json.loads(raw)["qualification"]
    seeds = {row["seed_id"]: row for row in qualified_seed_rows(manifest_path, family)}
    assignments = []
    for row in sample:
        proposal = parse(StoragePath(row["proposal"]).read_text())
        seed = seeds[row["seed_id"]]
        assignments.append(SeedAssignment(proposal.header.id, seed["seed_id"], seed["category"], seed.get("rule", "")))
    categories = Counter(assignment.category for assignment in assignments)
    declared_categories = receipt["category_quotas"].keys() | receipt["eligible_by_category"].keys()
    near = receipt["near_duplicate"]
    pool = SeedPoolEvidence(
        receipt["distinct_eligible_seeds"],
        receipt["eligible_by_category"],
        near["measured"],
        near["flags"],
        f"{near['ngrams']}-gram MinHash at estimated Jaccard {near['similarity_threshold']:.2f}",
        uri,
    )
    return FamilyPolicy(
        family,
        tuple(assignments),
        {category: categories[category] for category in sorted(declared_categories)},
        pool,
        {Axis.RULE: 0.25} if family == "arc-agi-2" else {},
        minimum_seed_capacity=minimum_capacity(family),
    )
