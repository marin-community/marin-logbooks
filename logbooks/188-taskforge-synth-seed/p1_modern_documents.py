# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage revision-pinned, licensed modern documents for long-context qualification."""

import argparse
import asyncio
import gzip
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import cycle, zip_longest
from urllib.parse import urlsplit

import httpx
from huggingface_hub import HfApi, HfFileSystem
from iris.cluster.client.job_info import get_job_info
from decon_variants import retrieval
from p1_decon import compare, read
from p1_document_registry import GOVINFO_LICENSE_RECEIPT, GOVINFO_REPOSITORY, GOVINFO_REVISION, document_assignments
from p1_documents import REQUEST_TYPES
from p1_long_seed_l2 import prepare as prepare_pairs
from p1_seed_l1 import source_screen_hashes
from p1_seeds import qualified_seed_rows
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

TOKENIZER = "marin-community/marin-tokenizer"
PYTHON_DOC_REVISION = "v3.13.5"
PYTHON_DOC_BASE = f"https://raw.githubusercontent.com/python/cpython/{PYTHON_DOC_REVISION}"
PYTHON_DOC_BUNDLES = (
    ("Containers and iteration", ("collections", "itertools", "functools")),
    ("Text data and formatting", ("csv", "string", "textwrap", "difflib", "unicodedata")),
    ("Data classes and typing", ("dataclasses", "typing", "types")),
    ("Numerical library reference", ("decimal", "fractions", "statistics", "math")),
    ("File paths and archiving", ("pathlib", "shutil", "zipfile", "tempfile")),
)
MAX_PER_STRATUM = 24
LONG_DOCUMENT_TOKENS = 32_768
PRIMARY_COUNT = 50
DOMAINS = {
    "finance": re.compile(r"\b(?:economic report|budget (?:summary|overview)|financial statements|consumer finance)\b", re.I),
    "healthcare": re.compile(
        r"\b(?:health insurance enrollment|health expenditures|healthcare workforce|community health needs|"
        r"medicare advantage|medicaid enrollment|community health centers|nursing workforce)\b", re.I
    ),
    "manuals": re.compile(
        r"\b(?:records management|tax (?:filing )?guide|accessibility handbook|transit planning guide|"
        r"application instructions|plain language handbook)\b", re.I
    ),
    "technology": re.compile(
        r"\b(?:digital accessibility|weather observation|data catalog|earth observation|renewable electricity|"
        r"digital services|data standards|software procurement|accessible information technology)\b", re.I
    ),
    "public-services": re.compile(r"\b(?:housing needs|public library|public transportation|consumer product)\b", re.I),
}
EXCLUDED = re.compile(
    r"\b(?:weapon|munitions|missile|exploit|malware|pathogen|biodefense|bioterror|viral vector)\w*\b", re.I
)
MODERN_YEAR = re.compile(r"^(?:20[12][0-9])(?:\D|$)")


def source_domain(title: str, date: str, metadata: dict) -> str | None:
    if not MODERN_YEAR.match(date or "") or EXCLUDED.search(title or ""):
        return None
    if str(metadata.get("license", "")).casefold() != "public domain":
        return None
    if urlsplit(metadata.get("url", "")).hostname != "www.govinfo.gov":
        return None
    return next((domain for domain, pattern in DOMAINS.items() if pattern.search(title or "")), None)


def inventory(output: StoragePath) -> None:
    job = get_job_info()
    if job is None:
        raise RuntimeError("Document intake must run in-region")
    fs = HfFileSystem(token=False)
    files = HfApi(token=False).list_repo_files(GOVINFO_REPOSITORY, repo_type="dataset", revision=GOVINFO_REVISION)
    shards = [
        f"datasets/{GOVINFO_REPOSITORY}@{GOVINFO_REVISION}/{name}"
        for name in sorted(files)
        if name.endswith(".json.gz")
    ]
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, token=False)
    eligible = Counter()
    sample = defaultdict(list)
    seen = set()
    for shard in shards[job.task_index :: job.num_tasks]:
        with fs.open(shard, "rb", block_size=8 * 1024**2) as handle, gzip.open(handle, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                metadata = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"]
                domain = source_domain(row["title"], str(row["date"]), metadata or {})
                text = row["text"]
                if domain is None or not text or EXCLUDED.search(text) or len(text) < 30_000:
                    continue
                token_count = len(tokenizer.encode(text, add_special_tokens=False))
                if token_count < 8192:
                    continue
                source_url = metadata["url"]
                if source_url in seen:
                    continue
                seen.add(source_url)
                length = "long" if token_count >= 32_768 else "medium"
                eligible[(domain, length)] += 1
                rank = sha256(source_url.encode()).hexdigest()
                rows = sample[(domain, length)]
                if len(rows) < MAX_PER_STRATUM or rank < rows[-1]["seed_id"]:
                    rows.append({
                        "seed_id": rank,
                        "title": row["title"],
                        "source_url": source_url,
                        "source_revision": f"{GOVINFO_REPOSITORY}@{GOVINFO_REVISION}",
                        "license": "public-domain",
                        "license_receipt": GOVINFO_LICENSE_RECEIPT,
                        "document_domain": domain,
                        "token_count": token_count,
                        "text": text,
                        "text_sha256": sha256(text.encode()).hexdigest(),
                    })
                    rows.sort(key=lambda item: item["seed_id"])
                    del rows[MAX_PER_STRATUM:]
        print("P1_MODERN_DOCUMENT_SHARD", job.task_index, {f"{domain}/{length}": count for (domain, length), count in eligible.items()}, flush=True)
    if not shards:
        raise ValueError("The pinned government document snapshot has no data shards")
    output_file = output / "parts" / f"{job.task_index}.json"
    output_file.write_text(json.dumps({"rows": [row for part in sample.values() for row in part]}, ensure_ascii=False))


def allocate(output: StoragePath) -> None:
    candidates = [
        row for part in sorted((output / "parts/*.json").glob(), key=str) for row in json.loads(part.read_bytes())["rows"]
    ]
    long = sorted((row for row in candidates if row["token_count"] >= 32_768), key=lambda row: row["seed_id"])
    facts = sorted(candidates, key=lambda row: (row["token_count"] >= 32_768, row["seed_id"]))
    assigned = document_assignments({"facts-grounding-v2": facts, "longbench-v2": long})
    screen = []
    for family, rows in assigned.items():
        (output / f"{family}.json").write_text(json.dumps(rows, ensure_ascii=False))
        print("P1_MODERN_DOCUMENT_POOL", family, len(rows), Counter(row["document_domain"] for row in rows), flush=True)
        screen.extend(
            {
                "id": row["seed_id"],
                "family": "long-document",
                "source": row["document_domain"],
                "target_tokens": 32_768 if family == "longbench-v2" else 8192,
                "token_count": row["token_count"],
                "text": row["text"],
                "repair": False,
                "repository": None,
            }
            for row in rows
        )
    lexical = output / "lexical"
    (lexical / "seed-screen-input.json").write_text(json.dumps(screen, ensure_ascii=False))
    (lexical / "receipt.json").write_text(json.dumps({"sampled": len(screen)}))


def inventory_technical_manuals(output: StoragePath) -> None:
    """Stage disjoint, licensed standard-library reference bundles."""
    if get_job_info() is None:
        raise RuntimeError("Document intake must run in-region")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, token=False)
    rows = []
    with httpx.Client(follow_redirects=True) as client:
        license_url = f"{PYTHON_DOC_BASE}/LICENSE"
        license_response = client.get(license_url)
        license_response.raise_for_status()
        notice = "Python Software Foundation documentation. Copyright and PSF License Version 2 apply."
        for title, modules in PYTHON_DOC_BUNDLES:
            sections = []
            for module in modules:
                url = f"{PYTHON_DOC_BASE}/Doc/library/{module}.rst"
                response = client.get(url)
                response.raise_for_status()
                sections.append(f"{url}\n\n{response.text}")
            text = f"{notice}\nLicense: {license_url}\n\n" + "\n\n".join(sections)
            token_count = len(tokenizer.encode(text, add_special_tokens=False))
            if token_count < 8192:
                continue
            reference = f"https://docs.python.org/release/3.13.5/library/{modules[0]}.html"
            checksum = sha256(text.encode()).hexdigest()
            rows.append({
                "seed_id": checksum,
                "title": title,
                "source_url": reference,
                "source_revision": f"python/cpython@{PYTHON_DOC_REVISION}",
                "license": "psf-2.0",
                "license_receipt": license_url,
                "license_text": license_response.text,
                "document_domain": "technical documentation",
                "token_count": token_count,
                "text": text,
                "text_sha256": checksum,
            })
    (output / "parts/technical.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False))
    print("P1_MODERN_TECHNICAL_DOCUMENTS", len(rows), flush=True)


def longbench_reserve_rows(
    legacy_rows: list[dict],
    screens: list[tuple[StoragePath, StoragePath]],
    references: StoragePath,
) -> list[dict]:
    """Recover disjoint candidates from already screened, licensed snapshots."""
    revisions = {
        row["source_revision"].rsplit(" ", 1)[-1].strip("()"): row
        for row in legacy_rows
        if row["source_revision"].endswith(".artifact.json") or row["source_revision"].endswith(".artifact.json)")
    }
    screened = source_screen_hashes(references, screens)
    by_source = defaultdict(list)
    for lexical, _ in screens:
        for row in read(lexical / "seed-screen-input.json"):
            parquet = row.get("source_parquet", "")
            artifact = parquet.partition("/outputs/main/")[0] + "/.artifact.json"
            provenance = revisions.get(artifact)
            digest = sha256(row["text"].encode()).hexdigest()
            if provenance is None or digest not in screened or row["token_count"] < LONG_DOCUMENT_TOKENS:
                continue
            by_source[row["source"]].append({
                "seed_id": row["seed_id"],
                "title": row["text"].lstrip().splitlines()[0][:120],
                "source": row["source"],
                "source_url": f"{parquet}#row={row['source_row']}",
                "source_revision": provenance["source_revision"],
                "license": provenance["license"],
                "license_receipt": provenance["license_receipt"],
                "document_domain": row["source"],
                "token_count": row["token_count"],
                "text": row["text"],
                "text_sha256": digest,
                "category": "single-document QA",
                "task_type": "single-document QA",
            })
    groups = [
        sorted(rows, key=lambda row: (row["token_count"], row["seed_id"])) for _, rows in sorted(by_source.items())
    ]
    return [row for batch in zip_longest(*groups) for row in batch if row is not None]


def combine(
    output: StoragePath,
    legacy: StoragePath,
    supplements: list[StoragePath],
    destination: StoragePath,
    *,
    modern_canary: bool = False,
    reserved_facts_manifest: StoragePath | None = None,
    reserve_screens: list[tuple[StoragePath, StoragePath]] | None = None,
    references: StoragePath | None = None,
) -> None:
    """Join independently screened modern rows to the pinned legacy population."""
    sources = [output, *supplements]
    seals = [source / "comparison/screened-seeds.json" for source in sources]
    screened = set()
    for seal in seals:
        modern_seal = json.loads(seal.read_bytes())
        screened.update(
            row["excerpt_sha256"] for row in modern_seal["rows"]
            if not row["l1_flag"] and row["l2_verdict"] == "INDEPENDENT"
        )
    pools = {}
    original = {}
    reserved = (
        qualified_seed_rows(reserved_facts_manifest, "facts-grounding-v2")
        if reserved_facts_manifest is not None
        else ()
    )
    if reserved_facts_manifest is not None and not reserved:
        raise ValueError("The reserved FACTS manifest is empty")
    families = ("longbench-v2",) if reserved_facts_manifest is not None else REQUEST_TYPES
    for family in families:
        path = legacy / family / "seeds.json"
        original[family] = json.loads(path.read_bytes())
        older = qualified_seed_rows(path, family)
        types = cycle(sorted(REQUEST_TYPES[family] - {"code repository", "structured data", "dialogue history", "in-context learning"}))
        candidates = [
            row for source in sources if (source / f"{family}.json").exists()
            for row in json.loads((source / f"{family}.json").read_bytes())
        ]
        modern = [
            {**row, "category": kind, "task_type": kind}
            for row, kind in zip(candidates, types)
            if row["text_sha256"] in screened
        ]
        extra = longbench_reserve_rows(older, reserve_screens, references) if reserve_screens and references else []
        pools[family] = modern if modern_canary else [*modern, *older, *extra]
    assigned = document_assignments(pools, reserved)
    for family in pools:
        rows = assigned.get(family, [])
        if len(rows) < (1 if modern_canary else PRIMARY_COUNT):
            raise ValueError(f"{family} has too few disjoint qualified documents: {len(rows)}")
        if reserved:
            rows = rows[:PRIMARY_COUNT]
        qualification = original[family]["qualification"]
        document = {
            "qualification": {
                **qualification,
                "category_quotas": dict(Counter(row["category"] for row in rows)),
                "eval_decontamination_receipt": {
                    "legacy": qualification["eval_decontamination_receipt"],
                    "modern": [str(seal) for seal in seals],
                    "reserve": [{"l1": str(left), "l2": str(right)} for left, right in reserve_screens or ()],
                },
            },
            "rows": [{key: value for key, value in row.items() if key != "seed_qualification"} for row in rows],
        }
        (destination / family / "seeds.json").write_text(json.dumps(document, ensure_ascii=False))
        print("P1_MODERN_DOCUMENT_MANIFEST", family, len(rows), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "technical", "allocate", "prepare-l2", "judge-l2", "combine"))
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--references", type=StoragePath)
    parser.add_argument("--legacy", type=StoragePath)
    parser.add_argument("--supplement", type=StoragePath, action="append", default=[])
    parser.add_argument("--manifest-output", type=StoragePath)
    parser.add_argument("--reserved-facts-manifest", type=StoragePath)
    parser.add_argument("--reserve-screen", nargs=2, type=StoragePath, action="append", metavar=("L1", "L2"))
    parser.add_argument("--modern-canary", action="store_true", help="Use the screened modern rows for a canary")
    args = parser.parse_args()
    if args.stage == "inventory":
        inventory(args.output)
    elif args.stage == "technical":
        inventory_technical_manuals(args.output)
    elif args.stage == "allocate":
        allocate(args.output)
    elif args.stage == "prepare-l2":
        if args.references is None:
            parser.error("L2 preparation requires the reference catalog")
        retrieval(str(args.output / "lexical"), str(args.references))
        prepare_pairs(args.output / "lexical", args.references, args.output / "comparison")
    elif args.stage == "judge-l2":
        comparison = args.output / "comparison"
        asyncio.run(compare(comparison, comparison / "pair-receipts"))
    else:
        if args.legacy is None:
            parser.error("Combining documents requires the pinned legacy manifests")
        if args.reserve_screen and (args.reserved_facts_manifest is None or args.references is None or args.modern_canary):
            parser.error("A reserve screen requires frozen FACTS, a reference catalog and a production refill")
        combine(
            args.output,
            args.legacy,
            args.supplement,
            args.manifest_output or args.output / "manifests",
            modern_canary=args.modern_canary,
            reserved_facts_manifest=args.reserved_facts_manifest,
            reserve_screens=args.reserve_screen,
            references=args.references,
        )


if __name__ == "__main__":
    main()
