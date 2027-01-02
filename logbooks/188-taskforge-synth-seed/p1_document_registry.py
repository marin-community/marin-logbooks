# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assign licensed documents once and screen long-context packet overlap."""

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import blake2b, sha256
from itertools import zip_longest
from urllib.parse import urlsplit

from overlap import ngrams

LONG_CONTEXT_FAMILIES = frozenset({"facts-grounding-v2", "longbench-v2", "mrcr"})
SHINGLE_SAMPLE_MODULUS = 8
MIN_SHARED_SHINGLES = 16
SHARED_CONTAINMENT = 0.10
GOVINFO_REPOSITORY = "common-pile/usgpo_filtered"
GOVINFO_REVISION = "b150cc2"
GOVINFO_LICENSE_RECEIPT = f"https://huggingface.co/datasets/{GOVINFO_REPOSITORY}/tree/{GOVINFO_REVISION}"
DENO_DOC_REVISION = "d80c71ec75a60ca180fc68c06b266274c4680d08"
DENO_DOC_BASE = f"https://raw.githubusercontent.com/denoland/docs/{DENO_DOC_REVISION}"

FACTS_DOMAINS = frozenset({"finance", "healthcare", "technical documentation", "legal", "retail"})
LEGAL_OPINION_TERMS = ("22", "23", "24")
FACTS_SOURCE_HOSTS = {
    "files.consumerfinance.gov": ("finance", "consumerfinance.gov"),
    "www.niddk.nih.gov": ("healthcare", "niddk.nih.gov"),
    "docs.deno.com": ("technical documentation", "deno.com"),
    "www.supremecourt.gov": ("legal", "supremecourt.gov"),
    "www.cpsc.gov": ("retail", "cpsc.gov"),
}
FACTS_OFFICIAL_RIGHTS = {
    "finance": (("f/documents/",), "https://www.consumerfinance.gov/privacy/website-privacy-policy/"),
    "healthcare": (("health-information/",), "https://www.niddk.nih.gov/copyright"),
    "legal": (
        tuple(f"opinions/{term}pdf/" for term in LEGAL_OPINION_TERMS),
        "https://www.law.cornell.edu/supremecourt/text/18-1150",
    ),
    "retail": (
        ("Business--Manufacturing/Business-Education/", "s3fs-public/"),
        "https://www.cpsc.gov/Safety-Education/Neighborhood-Safety-Network/Neighborhood-Safety-Network-Frequently-Asked-Questions",
    ),
}
CONTENT_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
CONTACT_EMAIL = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
THIRD_PARTY_NOTICE = re.compile(r"\ball rights reserved\b|\b(?:reproduced|reprinted) with permission\b|©", re.I)


def facts_publisher(source: str, domain: str) -> str:
    """Use a reviewed source-to-domain map, independent of intake labels."""
    match = FACTS_SOURCE_HOSTS.get(urlsplit(source).hostname or "")
    if match is None or match[0] != domain:
        raise ValueError(f"FACTS publisher does not support the declared document domain: {domain}")
    return match[1]


def balanced_facts_documents(rows: list[dict]) -> list[dict]:
    """Interleave independently sourced coverage across all required topic domains."""
    groups = defaultdict(list)
    for row in rows:
        domain = row["document_domain"]
        facts_publisher(row["source_url"], domain)
        groups[domain].append(row)
    if set(groups) != FACTS_DOMAINS:
        raise ValueError(f"FACTS qualified documents cover only {sorted(groups)}")
    return [
        row for batch in zip_longest(*(groups[domain] for domain in sorted(groups))) for row in batch if row is not None
    ]


def licensed_govinfo_document(row: dict) -> bool:
    """Recognize public-domain records from the pinned federal publishing intake."""
    source = urlsplit(row.get("source_url", ""))
    return (
        row.get("license") == "public-domain"
        and row.get("source_revision") == f"{GOVINFO_REPOSITORY}@{GOVINFO_REVISION}"
        and row.get("license_receipt") == GOVINFO_LICENSE_RECEIPT
        and source.scheme == "https"
        and source.hostname == "www.govinfo.gov"
        and source.path.startswith("/content/pkg/")
    )


def licensed_official_facts_document(row: dict) -> bool:
    """Bind a federal FACTS excerpt to its publisher, frozen bytes and rights notice."""
    domain = row.get("document_domain")
    rights = FACTS_OFFICIAL_RIGHTS.get(domain)
    source = urlsplit(row.get("source_url", ""))
    publisher = FACTS_SOURCE_HOSTS.get(source.netloc)
    if rights is None or publisher is None or publisher[0] != domain:
        return False
    paths, receipt = rights
    return (
        row.get("license") == "public-domain"
        and row.get("license_receipt") == receipt
        and CONTENT_REVISION.fullmatch(row.get("source_revision", "")) is not None
        and source.scheme == "https"
        and source.path.removeprefix("/id/").lstrip("/").startswith(paths)
        and THIRD_PARTY_NOTICE.search(row["text"]) is None
    )


def licensed_deno_document(row: dict) -> bool:
    """Check the license binding for technical pages from the pinned Deno repository."""
    source = urlsplit(row.get("source_url", ""))
    return (
        source.scheme == "https"
        and source.netloc == "docs.deno.com"
        and source.path.startswith("/runtime/")
        and row.get("document_domain") == "technical documentation"
        and row.get("license") == "mit"
        and row.get("source_revision") == f"denoland/docs@{DENO_DOC_REVISION}"
        and row.get("license_receipt") == f"{DENO_DOC_BASE}/LICENSE"
    )


@dataclass(frozen=True, slots=True)
class DocumentFingerprint:
    digest: str
    shingles: frozenset[int]


def document_fingerprint(text: str) -> DocumentFingerprint:
    """Summarize normalized content and a deterministic sample of its 13-grams."""
    digest = sha256()
    shingles = set()
    for gram in ngrams(text):
        value = " ".join(gram).encode()
        digest.update(value + b"\n")
        shingle = int.from_bytes(blake2b(value, digest_size=8).digest())
        if shingle % SHINGLE_SAMPLE_MODULUS == 0:
            shingles.add(shingle)
    return DocumentFingerprint(digest.hexdigest(), frozenset(shingles))


def shares_document(first: DocumentFingerprint, second: DocumentFingerprint) -> bool:
    """Detect identical documents or substantial shared excerpts."""
    if first.digest == second.digest:
        return True
    shared = len(first.shingles & second.shingles)
    return shared >= max(MIN_SHARED_SHINGLES, SHARED_CONTAINMENT * min(len(first.shingles), len(second.shingles)))


def document_assignments(pools: dict[str, list[dict]], reserved: Sequence[dict] = ()) -> dict[str, list[dict]]:
    """Interleave licensed pools while preserving documents already assigned."""
    assigned = defaultdict(list)
    documents = [document_fingerprint(row["text"]) for row in reserved]
    identities = {row["source_url"] for row in reserved}
    for index in range(max(map(len, pools.values()), default=0)):
        for family, rows in sorted(pools.items()):
            if index >= len(rows):
                continue
            row = rows[index]
            source = row["source_url"]
            fingerprint = document_fingerprint(row["text"])
            if source in identities or any(shares_document(fingerprint, prior) for prior in documents):
                continue
            identities.add(source)
            documents.append(fingerprint)
            assigned[family].append({**row, "document_sha256": fingerprint.digest})
    return dict(assigned)


class PacketDocuments:
    """Keep visible document fingerprints and source coverage for the packet."""

    def __init__(self) -> None:
        self.documents: list[tuple[str, str, str, DocumentFingerprint]] = []
        self.domains: dict[str, Counter] = defaultdict(Counter)

    def add(self, family: str, item: str, source: str, text: str, domain: str = "") -> dict[str, str]:
        fingerprint = document_fingerprint(text)
        if not fingerprint.shingles:
            raise ValueError(f"Missing solver-visible document: {family}/{item}")
        for existing_family, existing_item, existing_source, prior in self.documents:
            if (source and source == existing_source) or shares_document(fingerprint, prior):
                raise ValueError(f"Shared document: {existing_family}/{existing_item} and {family}/{item}")
        self.documents.append((family, item, source, fingerprint))
        host = urlsplit(source).hostname or ""
        category = domain or host or "original dialogue"
        self.domains[family][category] += 1
        return {"document_sha256": fingerprint.digest, "source_domain": category, "source_host": host}
