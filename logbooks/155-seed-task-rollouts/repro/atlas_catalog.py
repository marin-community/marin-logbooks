#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the live Atlas catalog and match pool sources to Atlas source ids by upstream repo.

The public Atlas endpoint serves only the admitted rows. The catalog Atlas loads
(`s3://marin-us-east-02a/marin/rl-data/catalog/production`) carries every status,
including Pending, Excluded and Deprecated declarations and their license
receipts, so this module reads the catalog and keeps the public payload as a
cross-check.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime as dt
import hashlib
import json
import logging
import re
import urllib.request
from collections.abc import Iterable
from typing import Any

import fsspec
from finestore.reader import ReadView
from finestore.rl.curation import CURRENT, INVENTORY, SNAPSHOTS
from finestore.rl.licenses import LicenseReceipt

log = logging.getLogger("atlas_catalog")

CATALOG_ROOT = "s3://marin-us-east-02a/marin/rl-data/catalog/production"
ATLAS_URL = "https://atlas.oa.dev/api/sources"
HF_DATASET_URL = re.compile(r"^https?://huggingface\.co/datasets/([^/]+/[^/]+)(?:/tree/([^/?#]+))?")

# Pool sources built by this program's own releases. The v4 pool consumes an
# upstream dataset and republishes it; the upstream repo is what the Atlas
# declaration names, so the mapping starts from there. `upstream` is the
# upstream HF repo path, `evidence` the file or artifact that records it.
UPSTREAM_OVERRIDES: dict[str, dict[str, str]] = {
    "openswe_oss": {
        "upstream": "GAIR/OpenSWE",
        "evidence": "repro/merge_v4.py OPENSWE_REPO is the TaskTrove GAIR OpenSWE build of GAIR/OpenSWE",
    },
    "swe_rebench_v2_1": {
        "upstream": "ibragim-bad/SWE-rebench-V2.1",
        "evidence": "repro/sources.json repo is the repaired republication of ibragim-bad/SWE-rebench-V2.1",
    },
    "calibforge": {
        "upstream": "AweAI-Team/CalibForge",
        "evidence": "the pool repo republishes AweAI-Team/CalibForge",
    },
    "math_tir": {
        "upstream": "nvidia/Nemotron-RL-Ultra-Training-Blends",
        "evidence": "repro/sources.json repo is the deduped TaskTrove build of the Nemotron Ultra blend",
    },
}

# Pool sources whose Atlas declaration names the upstream release rather than the
# upstream repo (a TaskTrove family such as the rebuilt Calibforge release). The
# mapping is explicit and carries its evidence; nothing is re-derived.
EXPLICIT_MAP: dict[str, dict[str, str]] = {
    "calibforge": {
        "atlas_id": "TaskTrove:smartie-calibforge-rebuilt-v1",
        "evidence": "the Atlas declaration is the rebuilt Calibforge release the pool republishes",
    },
}

POOL = "pool"
ATLAS = "atlas"


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def repo_path(value: str | None) -> tuple[str | None, str | None]:
    """Return (owner/name, revision) for a Hugging Face dataset URL or path."""
    if not value:
        return None, None
    match = HF_DATASET_URL.match(value)
    if match:
        return match.group(1), match.group(2)
    text = value.strip()
    if text.startswith("hf://datasets/"):
        text = text[len("hf://datasets/") :]
    owner, _, rest = text.partition("/")
    if not owner or not rest:
        return None, None
    name, _, tag = rest.partition("@")
    return f"{owner}/{name}", tag or None


def strip_json(value: Any) -> str | None:
    return json.dumps(value, sort_keys=True) if value else None


def summarize_receipt(receipt: dict[str, Any] | None) -> dict[str, Any]:
    """Return the Atlas license verdict and lineage for a receipt.

    Imports the receipt model so the verdict is the same derived classification
    Atlas displays, never a re-derivation of the license.
    """
    if not receipt:
        return {
            "verdict": None,
            "license_ids": [],
            "lineage": None,
            "receipt_json": None,
            "resolved_at": None,
            "resolver_version": None,
        }
    parsed = LicenseReceipt.model_validate(receipt)
    lineage = {
        "source_id": parsed.source_id,
        "dataset_id": parsed.dataset_id,
        "revision": parsed.revision,
        "resolver_version": parsed.resolver_version,
        "resolved_at": parsed.resolved_at,
        "resolved_source": parsed.resolved_source.model_dump() if parsed.resolved_source else None,
        "wrapper_chain": [item.model_dump() for item in parsed.wrapper_chain],
        "decisions": [item.model_dump() for item in parsed.decisions],
        "license_ids": list(parsed.license_ids),
        "classification": parsed.classification.value,
        "bundled_third_party": parsed.bundled_third_party,
        "model_generated_outputs": parsed.model_generated_outputs,
        "evidence": [
            {
                "url": item.url,
                "kind": item.kind,
                "sha256": item.sha256,
                "license_ids": list(item.license_ids),
                "restrictive_terms": item.restrictive_terms,
                "unidentified_third_party_terms": item.unidentified_third_party_terms,
            }
            for item in parsed.evidence
        ],
    }
    return {
        "verdict": parsed.classification.value,
        "license_ids": [item for item in parsed.license_ids if item != "missing"],
        "lineage": lineage,
        "receipt_json": receipt,
        "resolved_at": parsed.resolved_at,
        "resolver_version": parsed.resolver_version,
    }


@dataclasses.dataclass(frozen=True)
class AtlasSource:
    id: str
    status: str
    kind: str
    display_name: str
    origin: str
    upstream_dataset: str
    upstream_name: str
    subset: str | None
    variant: str | None
    dataset_id: str | None
    dataset_revision: str | None
    url: str | None
    pipeline_source: str | None
    pipeline_revision: str | None
    license_receipt: dict[str, Any] | None
    data_restriction: str | None
    replacement_source_id: str | None
    duplicate_group: dict[str, Any] | None
    exclusion_reason: str | None
    notes: str
    source: str  # "catalog" or "api"

    @property
    def repo_keys(self) -> set[str]:
        """Normalized owner/name keys this declaration can be reached by.

        TaskTrove-style upstream names separate owner, repo and subset with a
        double underscore (`GAIR__OpenSWE__openswe_oss`), so the first two parts
        are the upstream repo.
        """
        keys: set[str] = set()
        for value in (self.url, self.dataset_id, self.pipeline_source, self.upstream_dataset):
            repo, _ = repo_path(value)
            if repo:
                keys.add(normalize(repo))
        for value in (self.upstream_dataset, self.upstream_name):
            parts = str(value or "").split("__")
            if len(parts) >= 3:
                keys.add(normalize(f"{parts[0]}/{parts[1]}"))
        return keys

    @property
    def subset_keys(self) -> set[str]:
        """Normalized upstream-subset keys: the last path element of each name."""
        keys: set[str] = set()
        for value in (self.upstream_dataset, self.upstream_name, self.id.split(":", 1)[-1], self.dataset_id):
            if not value:
                continue
            text = str(value).replace("__", "/")
            leaf = text.split("/")[-1]
            leaf = leaf.split("@")[0]
            if leaf:
                keys.add(normalize(leaf))
        return keys

    @property
    def canonical_id(self) -> str | None:
        """The parent this declaration collapsed into, when the catalog records one."""
        if self.replacement_source_id:
            return self.replacement_source_id
        group = self.duplicate_group or {}
        canonical = group.get("canonical_source_id")
        return canonical if canonical and canonical != self.id else None

    def as_row(self) -> dict[str, Any]:
        return {
            "atlas_source_id": self.id,
            "status": self.status,
            "kind": self.kind,
            "display_name": self.display_name,
            "origin": self.origin,
            "upstream_dataset": self.upstream_dataset,
            "upstream_name": self.upstream_name,
            "subset": self.subset,
            "variant": self.variant,
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
            "url": self.url,
            "pipeline_source": self.pipeline_source,
            "pipeline_revision": self.pipeline_revision,
            "license_receipt": self.license_receipt,
            "data_restriction": self.data_restriction,
            "replacement_source_id": self.replacement_source_id,
            "duplicate_group": self.duplicate_group,
            "exclusion_reason": self.exclusion_reason,
            "source": self.source,
        }


def atlas_source_from_record(record: dict[str, Any], source: str) -> AtlasSource:
    pipeline = record.get("pipeline") or {}
    return AtlasSource(
        id=record["id"],
        status=(record.get("status") or "").strip(),
        kind=record.get("kind") or "",
        display_name=record.get("display_name") or "",
        origin=str(record.get("origin") or ""),
        upstream_dataset=str(record.get("upstream_dataset") or ""),
        upstream_name=str(record.get("upstream_name") or ""),
        subset=record.get("subset"),
        variant=record.get("variant"),
        dataset_id=record.get("dataset_id"),
        dataset_revision=record.get("dataset_revision"),
        url=record.get("url"),
        pipeline_source=pipeline.get("source"),
        pipeline_revision=pipeline.get("revision"),
        license_receipt=record.get("license_receipt"),
        data_restriction=record.get("data_restriction"),
        replacement_source_id=record.get("replacement_source_id"),
        duplicate_group=record.get("duplicate_group"),
        exclusion_reason=record.get("exclusion_reason"),
        notes=(record.get("notes") or "").strip(),
        source=source,
    )


def read_catalog_sources(catalog_root: str = CATALOG_ROOT) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read every source declaration in the published catalog, whatever its status.

    Rows are read raw: the published declaration schema advances with main, and
    this pass needs only the identity, status, upstream and license fields, so
    model validation would tie it to one finestore revision.
    """
    view = ReadView(catalog_root)
    current = view.point(CURRENT, name="latest")
    if current is None:
        raise FileNotFoundError(f"No published curation catalog at {catalog_root}")
    snapshot_id = current["snapshot_id"]
    snapshot = view.point(SNAPSHOTS, snapshot_id=snapshot_id)
    if snapshot is None:
        raise ValueError("Catalog pointer refers to a missing snapshot")
    records = []
    for row in view.iter_rows(
        INVENTORY,
        columns=[
            "snapshot_id",
            "id",
            "declaration",
            "assessment_key",
            "latest_attempt_status",
            "measured_task_count",
        ],
        where=[("snapshot_id", "==", snapshot_id)],
    ):
        declaration = dict(row["declaration"] or {})
        declaration["id"] = declaration.get("id") or row["id"]
        declaration["snapshot_source_id"] = row["id"]
        declaration["assessment_key"] = row.get("assessment_key")
        declaration["latest_attempt_status"] = str(row.get("latest_attempt_status") or "")
        declaration["measured_task_count"] = row.get("measured_task_count")
        records.append(declaration)
    meta = {
        "catalog_root": catalog_root,
        "snapshot_id": snapshot_id,
        "created_at": str(snapshot["created_at"]),
        "source_count": int(snapshot["source_count"]),
        "rows": len(records),
    }
    if len(records) != meta["source_count"]:
        raise ValueError(f"Catalog read {len(records)} sources but its snapshot declares {meta['source_count']}")
    return records, meta


def fetch_public_atlas(url: str = ATLAS_URL) -> tuple[list[dict[str, Any]], bytes, dict[str, Any]]:
    request = urllib.request.Request(url, headers={"User-Agent": "marin-atlas-relink/1.0"})
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                raw = response.read()
            payload = json.loads(raw)
            return payload["sources"], raw, payload
        except Exception as error:  # network errors are retried, then the job fails
            last_error = error
            log.warning("Atlas fetch attempt %d failed: %s", attempt + 1, error)
    raise RuntimeError(f"Could not fetch the live Atlas catalog: {last_error}")


def catalog_index(sources: Iterable[AtlasSource]) -> dict[str, list[AtlasSource]]:
    index: dict[str, list[AtlasSource]] = collections.defaultdict(list)
    for item in sources:
        for key in item.repo_keys:
            index[key].append(item)
    return index


POOL_REPO_PREFIXES = ("tasktrove_",)
# TaskTrove slugs keep the publisher namespace (`laion_`) that the Atlas upstream
# name carries as the part before its double underscore.
POOL_NAMESPACES = ("laion_", "dcagent_", "dcagent2_", "xiaomimimo_", "sankalpkj_", "gair_")


def pool_subset_keys(slug: str) -> set[str]:
    keys = {normalize(slug)}
    for prefix in POOL_REPO_PREFIXES:
        if slug.startswith(prefix):
            rest = slug[len(prefix) :]
            keys.add(normalize(rest))
            for namespace in POOL_NAMESPACES:
                if rest.startswith(namespace):
                    keys.add(normalize(rest[len(namespace) :]))
    return keys


GENERIC_TOKENS = {
    "dataset",
    "datasets",
    "data",
    "rl",
    "sft",
    "train",
    "training",
    "tasks",
    "task",
    "env",
    "envs",
    "environment",
    "environments",
    "bench",
    "benchmark",
    "v1",
    "v2",
    "v3",
    "v4",
    "v0",
    "the",
    "and",
}


def name_tokens(value: str) -> set[str]:
    tokens = {token for token in re.split(r"[^a-z0-9]+", (value or "").lower()) if token}
    return tokens - GENERIC_TOKENS


def near_miss_ids(repo: str, sources: Iterable[AtlasSource], limit: int = 3) -> list[str]:
    """List Atlas ids that share repo-name tokens, for a reader to adjudicate."""
    wanted = name_tokens(repo)
    if not wanted:
        return []
    scored = []
    for item in sources:
        shared = wanted & name_tokens(f"{item.id} {item.upstream_name} {item.display_name}")
        if len(shared) >= 2:
            scored.append((len(shared), item.id))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [source_id for _, source_id in scored[:limit]]


def _pick(
    candidates: list[AtlasSource], subset_keys: set[str], revision: str | None
) -> tuple[AtlasSource | None, str | None]:
    """Pick one declaration from several sharing an upstream repo."""
    if len(candidates) == 1:
        return candidates[0], None
    narrowed = [item for item in candidates if item.subset_keys & subset_keys]
    if len(narrowed) == 1:
        return narrowed[0], "repo_plus_subset"
    if revision:
        narrowed = [item for item in candidates if item.dataset_revision == revision]
        if len(narrowed) == 1:
            return narrowed[0], "repo_plus_revision"
    # A repo can publish the same population as a top-level declaration and as a
    # named split (`ProofNet-Verified` and `ProofNet-Verified/eval`); the
    # top-level declaration is the source the pool sampled.
    top_level = [item for item in candidates if "/" not in item.id.split(":", 1)[-1]]
    if len(top_level) == 1:
        return top_level[0], "repo_top_level"
    return None, None


def match_pool_source(
    pool: dict[str, Any],
    index: dict[str, list[AtlasSource]],
    by_id: dict[str, AtlasSource],
    sources: list[AtlasSource],
) -> dict[str, Any]:
    """Match one pool source to an Atlas declaration and record how it matched."""
    explicit = EXPLICIT_MAP.get(pool["slug"])
    if explicit:
        target = by_id.get(explicit["atlas_id"])
        if target is None:
            raise ValueError(f"Explicit Atlas id {explicit['atlas_id']} for {pool['slug']} is not in the live catalog")
        return {
            "atlas_source_id": target.id,
            "atlas_match_method": "explicit_release",
            "atlas_match_basis": explicit["evidence"],
            "atlas_match_candidates": [],
            "atlas_source": target,
            "atlas_parent": target.canonical_id,
        }

    upstream = UPSTREAM_OVERRIDES.get(pool["slug"], {})
    repo = upstream.get("upstream") or pool.get("repo")
    owner, _, name = str(repo).partition("/")
    repo_key = normalize(repo)
    subset_keys = pool_subset_keys(pool["slug"])
    chosen: AtlasSource | None = None
    method: str | None = None
    candidates = sorted(index.get(repo_key, []), key=lambda item: (item.status != "Available", item.id))
    candidate_ids: list[str] = []

    if candidates:
        chosen, method = _pick(candidates, subset_keys, pool.get("revision"))
        if chosen is not None:
            method = method or "repo_exact"
        else:
            # A hub repo such as TaskTrove publishes its subsets as separate
            # declarations that never name the hub in a repo field, so the
            # subset name is the discriminator once the repo cannot decide.
            subset_matches = [item for item in sources if item.subset_keys & subset_keys]
            subset_matches.sort(key=lambda item: (item.status != "Available", item.id))
            if len(subset_matches) == 1:
                chosen, method = subset_matches[0], "upstream_subset"
            else:
                candidate_ids = [item.id for item in subset_matches or candidates]
    else:
        # Atlas declarations sometimes drop the owner. Accept the name when the
        # declaration's origin is the same owner, never on the name alone.
        name_only = [
            item
            for item in sources
            if normalize(item.id.split(":", 1)[-1].split("/")[0]) == normalize(name)
            and normalize(item.origin) == normalize(owner)
        ]
        name_only.sort(key=lambda item: (item.status != "Available", item.id))
        if name_only:
            chosen, method = _pick(name_only, subset_keys, pool.get("revision"))
            if chosen is not None:
                method = "repo_name_plus_origin"
            else:
                candidate_ids = [item.id for item in name_only]
        else:
            # An upstream name may carry the repo plus a subset path
            # (`Goedel-Prover-V3-train/iter1`); match on the repo prefix.
            prefixed = [item for item in sources if normalize(item.upstream_dataset).startswith(repo_key)]
            prefixed.sort(key=lambda item: (item.status != "Available", item.id))
            if prefixed:
                chosen, method = _pick(prefixed, subset_keys, pool.get("revision"))
                if chosen is not None:
                    method = "repo_prefix_plus_subset"
                else:
                    candidate_ids = [item.id for item in prefixed]

    if chosen is None and not candidate_ids:
        # A hub repository (TaskTrove and friends) publishes one declaration per
        # upstream subset, so the subset name is the only discriminator.
        subset_matches = [item for item in sources if item.subset_keys & subset_keys]
        subset_matches.sort(key=lambda item: (item.status != "Available", item.id))
        if len(subset_matches) == 1:
            chosen, method = subset_matches[0], "upstream_subset"
        elif len(subset_matches) > 1:
            candidate_ids = [item.id for item in subset_matches]

    if chosen is None:
        basis = f"no live Atlas declaration names upstream repo {repo}"
        method = "no_atlas_entry"
        if candidate_ids:
            basis = (
                f"upstream repo {repo} has {len(candidate_ids)} Atlas declarations and the pool subset "
                f"{sorted(subset_keys)} matches none of them"
            )
            method = "atlas_repo_multiple_entries"
        # The license is a property of the upstream repo, not of one subset, so a
        # repo whose declarations all carry the same license can still supply it.
        candidates_with_receipts = [
            (item, summarize_receipt(item.license_receipt))
            for item in sources
            if item.id in set(candidate_ids) and item.license_receipt
        ]
        usable = [(item, receipt) for item, receipt in candidates_with_receipts if receipt["license_ids"]]
        licenses = {(receipt["verdict"], tuple(receipt["license_ids"])) for _, receipt in usable}
        if usable and len(licenses) == 1:
            return {
                "atlas_source_id": None,
                "atlas_match_method": "repo_license_only",
                "atlas_match_basis": (
                    f"{basis}; all {len(usable)} receipted candidate declarations carry the same license "
                    f"{sorted(licenses)[0]}"
                ),
                "atlas_match_candidates": sorted(candidate_ids),
                "atlas_license_source": sorted(usable, key=lambda pair: pair[0].id)[0][0],
            }
        return {
            "atlas_source_id": None,
            "atlas_match_method": method,
            "atlas_match_basis": basis,
            "atlas_match_candidates": sorted(candidate_ids),
            "atlas_near_misses": near_miss_ids(repo, sources),
        }

    basis = f"upstream repo {repo}"
    if method == "repo_plus_subset":
        basis += f" with upstream subset {sorted(chosen.subset_keys & subset_keys)[0]}"
    elif method == "repo_plus_revision":
        basis += f" at revision {chosen.dataset_revision}"
    elif method == "repo_name_plus_origin":
        basis += f" named by {chosen.id} (declaration drops the owner; origin {chosen.origin})"
    elif method == "repo_prefix_plus_subset":
        basis += f" via its subset path {chosen.upstream_dataset}"
    elif method == "repo_top_level":
        basis += f" via its top-level declaration {chosen.id}"
    elif method == "upstream_subset":
        basis += f" via upstream subset {sorted(chosen.subset_keys & subset_keys)[0]}"
    if upstream:
        basis += f" ({upstream['evidence']})"
    return {
        "atlas_source_id": chosen.id,
        "atlas_match_method": method,
        "atlas_match_basis": basis,
        "atlas_match_candidates": [],
        "atlas_source": chosen,
        "atlas_parent": chosen.canonical_id,
    }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def read_json_remote(path: str) -> Any:
    fs, fs_path = fsspec.core.url_to_fs(path)
    with fs.open(fs_path, "rb") as handle:
        return json.loads(handle.read())
