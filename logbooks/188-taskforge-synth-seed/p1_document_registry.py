# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assign licensed documents once and screen long-context packet overlap."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import blake2b, sha256
from urllib.parse import urlsplit

from overlap import ngrams

LONG_CONTEXT_FAMILIES = frozenset({"facts-grounding-v2", "longbench-v2", "mrcr"})
SHINGLE_SAMPLE_MODULUS = 8
MIN_SHARED_SHINGLES = 16
SHARED_CONTAINMENT = 0.10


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


def document_assignments(pools: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Interleave the licensed source pools and retain a source at most once."""
    assigned = defaultdict(list)
    documents = []
    identities = set()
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
