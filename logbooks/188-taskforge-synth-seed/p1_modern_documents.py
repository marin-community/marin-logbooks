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
from io import BytesIO
from itertools import cycle, zip_longest
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup
from decon_variants import retrieval
from huggingface_hub import HfApi, HfFileSystem
from iris.cluster.client.job_info import get_job_info
from p1_decon import compare, read
from p1_document_registry import (
    GOVINFO_LICENSE_RECEIPT,
    GOVINFO_REPOSITORY,
    GOVINFO_REVISION,
    balanced_facts_documents,
    document_assignments,
    facts_publisher,
)
from p1_documents import REQUEST_TYPES
from p1_long_seed_l2 import prepare as prepare_pairs
from p1_seed_l1 import source_screen_hashes
from p1_seeds import qualified_seed_rows
from pypdf import PdfReader
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

TOKENIZER = "marin-community/marin-tokenizer"
PYTHON_DOC_REVISION = "v3.13.5"
PYTHON_DOC_BASE = f"https://raw.githubusercontent.com/python/cpython/{PYTHON_DOC_REVISION}"
PYTHON_DOC_BUNDLES = (
    ("Containers and iteration", ("collections", "itertools", "functools")),
    ("Text data and formatting", ("string", "textwrap", "difflib", "pprint")),
    ("Data classes and typing", ("dataclasses", "typing", "types")),
    ("Numerical library reference", ("decimal", "fractions", "statistics", "math")),
    ("File paths and archiving", ("pathlib", "shutil", "zipfile", "tempfile")),
    ("Command-line interfaces and diagnostics", ("argparse", "logging", "warnings")),
    ("Calendar, dates and time zones", ("datetime", "calendar", "zoneinfo")),
    ("Structured file formats", ("csv", "json", "tomllib", "configparser")),
    ("Language inspection and tokenization", ("inspect", "tokenize", "dis")),
    ("Database files and binary layouts", ("sqlite3", "struct", "mmap")),
    ("Testing and measuring runtime behavior", ("unittest", "timeit", "tracemalloc")),
    ("Ordered collections and lookup", ("bisect", "heapq", "operator")),
    ("Arrays, enumerations and copying", ("array", "enum", "copy")),
    ("Text streams and newline handling", ("io", "codecs", "unicodedata")),
    ("Directories, paths and matching", ("os.path", "glob", "fnmatch")),
    ("Language syntax and evaluation", ("ast", "symtable", "keyword")),
    ("Test fixtures and interactive examples", ("unittest.mock", "doctest", "trace")),
)
RETAIL_INDEX = "https://www.cpsc.gov/Business--Manufacturing/Business-Education"
LEGAL_INDEX = "https://www.supremecourt.gov/opinions/slipopinion/24"
HEALTH_ROOT = "https://www.niddk.nih.gov/health-information"
FINANCE_ROOT = "https://files.consumerfinance.gov/f/documents/"
BREADTH_LICENSES = {
    "finance": "https://www.consumerfinance.gov/privacy/website-privacy-policy/",
    "healthcare": "https://www.niddk.nih.gov/copyright",
    "legal": "https://www.law.cornell.edu/supremecourt/text/18-1150",
    "retail": (
        "https://www.cpsc.gov/Safety-Education/Neighborhood-Safety-Network/Neighborhood-Safety-Network-Frequently-Asked-Questions"
    ),
}
FINANCE_REPORTS = (
    "cfpb_financial-literacy-fy-2023_annual-report_2024-08.pdf",
    "cfpb_consumer-credit-card-market-report_2023.pdf",
    "cfpb_overdraft-nsf-report_2023-12.pdf",
    "cfpb_fdcpa-annual-report_2023-11.pdf",
    "cfpb_college-banking-and-credit-card-agreements-report_2024-12.pdf",
    "cfpb_credit-card-penalty-fees_final-rule_2024-01.pdf",
    "cfpb_spring-2026-semi-annual-report.pdf_202610.pdf",
    "cfpb_making-ends-meet_2024-11.pdf",
    "cfpb_consumer-complaints-throughout-credit-life-cycle_report_2021-09.pdf",
    "cfpb_fcra-611e-report_2025-12.pdf",
)
HEALTH_GUIDES = (
    "diabetes/overview/healthy-living-with-diabetes",
    "weight-management/adult-overweight-obesity",
    "kidney-disease/chronic-kidney-disease-ckd/eating-nutrition",
    "digestive-diseases/constipation",
    "digestive-diseases/gallstones",
    "digestive-diseases/celiac-disease",
    "digestive-diseases/irritable-bowel-syndrome",
    "weight-management/keeping-a-healthy-weight",
    "digestive-diseases/acid-reflux-ger-gerd-adults",
    "digestive-diseases/diverticular-disease",
    "digestive-diseases/hemorrhoids",
    "digestive-diseases/irritable-bowel-syndrome/diagnosis",
    "digestive-diseases/gallstones/definition-facts",
    "kidney-disease/kidney-stones",
    "urologic-diseases/bladder-control-problems",
    "endocrine-diseases/hypothyroidism",
    "endocrine-diseases/hyperthyroidism",
)
RETAIL_GUIDES = (
    "/id/Business--Manufacturing/Business-Education/Business-Guidance/Retailers-Product-Safety-and-Your-Responsibilities",
    "/s3fs-public/ResellersGuide_0.pdf",
    "/s3fs-public/600.pdf",
    "/s3fs-public/254_ResellersGuide_2-5-25.pdf",
    "/Business--Manufacturing/Business-Education/Business-Guidance/Carriages-and-Strollers",
    "/Business--Manufacturing/Business-Education/Toy-Safety",
    "/Business--Manufacturing/Business-Education/ResaleThrift-Stores-Information-Center/Stop-Online-Sale-of-Recalled-Products",
    "/Business--Manufacturing/Business-Education/FAQ?p=3071&tid%5B3119%5D=3119",
    "/Business--Manufacturing/Business-Education/FAQ?p=3053&tid%5B3055%5D=3055",
    "/Business--Manufacturing/Business-Education/FAQ?p=3043&tid%5B3044%5D=3044",
)
MAX_PER_STRATUM = 24
LONG_DOCUMENT_TOKENS = 32_768
PRIMARY_COUNT = 50
FACTS_CONTEXT_CHAR_LIMIT = 60_000
FACTS_MIN_DOCUMENT_TOKENS = 1000
OFFICIAL_DOMAINS = ("legal", "retail", "finance", "healthcare")
DOMAINS = {
    "finance": re.compile(
        r"\b(?:economic report|budget (?:summary|overview)|financial statements|consumer finance)\b", re.I
    ),
    "healthcare": re.compile(
        r"\b(?:health insurance enrollment|health expenditures|healthcare workforce|community health needs|"
        r"medicare advantage|medicaid enrollment|community health centers|nursing workforce)\b",
        re.I,
    ),
    "manuals": re.compile(
        r"\b(?:records management|tax (?:filing )?guide|accessibility handbook|transit planning guide|"
        r"application instructions|plain language handbook)\b",
        re.I,
    ),
    "technology": re.compile(
        r"\b(?:digital accessibility|weather observation|data catalog|earth observation|renewable electricity|"
        r"digital services|data standards|software procurement|accessible information technology)\b",
        re.I,
    ),
    "public-services": re.compile(r"\b(?:housing needs|public library|public transportation|consumer product)\b", re.I),
}
EXCLUDED = re.compile(
    r"\b(?:weapon|munitions|missile|exploit|malware|pathogen|biodefense|bioterror|viral vector)\w*\b", re.I
)
CONTACT_EMAIL = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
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
        f"datasets/{GOVINFO_REPOSITORY}@{GOVINFO_REVISION}/{name}" for name in sorted(files) if name.endswith(".json.gz")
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
                    rows.append(
                        {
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
                        }
                    )
                    rows.sort(key=lambda item: item["seed_id"])
                    del rows[MAX_PER_STRATUM:]
        print(
            "P1_MODERN_DOCUMENT_SHARD",
            job.task_index,
            {f"{domain}/{length}": count for (domain, length), count in eligible.items()},
            flush=True,
        )
    if not shards:
        raise ValueError("The pinned government document snapshot has no data shards")
    output_file = output / "parts" / f"{job.task_index}.json"
    output_file.write_text(json.dumps({"rows": [row for part in sample.values() for row in part]}, ensure_ascii=False))


def allocate(output: StoragePath, *, facts_breadth: bool = False, supplements: tuple[StoragePath, ...] = ()) -> None:
    candidates = [
        row
        for source in (output, *supplements)
        for part in sorted((source / "parts/*.json").glob(), key=str)
        for row in json.loads(part.read_bytes())["rows"]
    ]
    if facts_breadth:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, token=False)
        for row in candidates:
            cleaned = CONTACT_EMAIL.sub("[contact removed]", row["text"])
            if len(cleaned) > FACTS_CONTEXT_CHAR_LIMIT:
                excerpt = cleaned[:FACTS_CONTEXT_CHAR_LIMIT]
                cleaned = excerpt.rsplit("\n", 1)[0] or excerpt
            if cleaned != row["text"]:
                checksum = sha256(cleaned.encode()).hexdigest()
                row.update(
                    text=cleaned,
                    text_sha256=checksum,
                    seed_id=checksum,
                    token_count=len(tokenizer.encode(cleaned, add_special_tokens=False)),
                )
    long = sorted((row for row in candidates if row["token_count"] >= 32_768), key=lambda row: row["seed_id"])
    facts = sorted(candidates, key=lambda row: (row["token_count"] >= 32_768, row["seed_id"]))
    facts_family = "facts-grounding-v2"
    if facts_breadth:
        facts = document_assignments({facts_family: balanced_facts_documents(facts)})[facts_family]
        facts = balanced_facts_documents(facts)
    pools = {facts_family: facts}
    if not facts_breadth:
        pools["longbench-v2"] = long
    assigned = document_assignments(pools)
    screen = []
    for family, rows in assigned.items():
        (output / f"{family}.json").write_text(json.dumps(rows, ensure_ascii=False))
        print("P1_MODERN_DOCUMENT_POOL", family, len(rows), Counter(row["document_domain"] for row in rows), flush=True)
        screen.extend(
            {
                "id": row["seed_id"],
                "family": "long-document",
                "source": row["document_domain"],
                "target_tokens": 32_768 if family == "longbench-v2" else min(8192, row["token_count"]),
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
            if token_count < FACTS_MIN_DOCUMENT_TOKENS:
                continue
            reference = f"https://docs.python.org/release/3.13.5/library/{modules[0]}.html"
            checksum = sha256(text.encode()).hexdigest()
            rows.append(
                {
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
                }
            )
    (output / "parts/technical.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False))
    print("P1_MODERN_TECHNICAL_DOCUMENTS", len(rows), flush=True)


def indexed_links(client: httpx.Client, index: str, relevant) -> list[tuple[str, str]]:
    response = client.get(index)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    return list(
        dict.fromkeys(
            (urljoin(index, anchor["href"]), anchor.get_text(" ", strip=True) or anchor.get("title", ""))
            for anchor in soup.find_all("a", href=True)
            if relevant(anchor["href"])
        )
    )


def official_document_text(response: httpx.Response) -> str:
    if str(response.url).lower().endswith(".pdf") or "application/pdf" in response.headers.get("content-type", ""):
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(response.content)).pages)
    soup = BeautifulSoup(response.text, "html.parser")
    main = soup.find("main") or soup.find("article")
    if main is None:
        return ""
    for section in main.select("nav, footer, script, style, figure, .breadcrumb"):
        section.decompose()
    return main.get_text("\n", strip=True)


def inventory_official_documents(output: StoragePath, domain: str | None = None) -> None:
    """Freeze federal text and provenance before it enters the usual L1/L2 screen."""
    if get_job_info() is None:
        raise RuntimeError("Document intake must run in-region")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, token=False)
    rows = []
    with httpx.Client(follow_redirects=True) as client:
        for subject in (domain,) if domain else OFFICIAL_DOMAINS:
            candidates = official_candidates(client, subject)
            domain_count = 0
            skipped = Counter()
            for url, title in candidates:
                facts_publisher(url, subject)
                if EXCLUDED.search(title):
                    skipped["title"] += 1
                    continue
                response = client.get(url)
                if response.status_code in {403, 404, 410}:
                    skipped[f"http_{response.status_code}"] += 1
                    continue
                response.raise_for_status()
                facts_publisher(str(response.url), subject)
                text = CONTACT_EMAIL.sub("[contact removed]", official_document_text(response))
                if not text or EXCLUDED.search(text):
                    skipped["excluded_or_empty"] += 1
                    continue
                count = len(tokenizer.encode(text, add_special_tokens=False))
                if count < FACTS_MIN_DOCUMENT_TOKENS or count > 65_536:
                    skipped["length"] += 1
                    continue
                checksum = sha256(text.encode()).hexdigest()
                rows.append(
                    {
                        "seed_id": checksum,
                        "title": title or urlsplit(url).path.rsplit("/", 1)[-1],
                        "source_url": url,
                        "source_revision": "sha256:" + sha256(response.content).hexdigest(),
                        "license": "public-domain",
                        "license_receipt": BREADTH_LICENSES[subject],
                        "document_domain": subject,
                        "token_count": count,
                        "text": text,
                        "text_sha256": checksum,
                    }
                )
                domain_count += 1
                if domain_count == 18:
                    break
            print("P1_FACTS_OFFICIAL_DOCUMENTS", subject, domain_count, len(candidates), dict(skipped), flush=True)
    name = f"official-{domain}" if domain else "official"
    (output / f"parts/{name}.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False))


def official_candidates(client: httpx.Client, domain: str) -> list[tuple[str, str]]:
    if domain == "legal":
        return indexed_links(
            client, LEGAL_INDEX, lambda href: "24pdf/" in href.lower() and href.lower().endswith(".pdf")
        )
    if domain == "retail":
        retail = indexed_links(client, RETAIL_INDEX, lambda href: "/Business-Guidance/" in href and href.count("/") >= 4)
        return list(dict.fromkeys([(urljoin(RETAIL_INDEX, path), "") for path in RETAIL_GUIDES] + retail))
    if domain == "finance":
        return [(urljoin(FINANCE_ROOT, path), "") for path in FINANCE_REPORTS]
    if domain == "healthcare":
        return [(f"{HEALTH_ROOT}/{path}", "") for path in HEALTH_GUIDES]
    raise ValueError(f"Unknown official document domain: {domain}")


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
            by_source[row["source"]].append(
                {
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
                }
            )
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
    facts_breadth: bool = False,
    reserved_longbench_manifest: StoragePath | None = None,
    references: StoragePath | None = None,
) -> None:
    """Join independently screened modern rows to the pinned legacy population."""
    sources = [output, *supplements]
    seals = [source / "comparison/screened-seeds.json" for source in sources]
    screened = set()
    for seal in seals:
        modern_seal = json.loads(seal.read_bytes())
        screened.update(
            row["excerpt_sha256"]
            for row in modern_seal["rows"]
            if not row["l1_flag"] and row["l2_verdict"] == "INDEPENDENT"
        )
    pools = {}
    original = {}
    reserved = (
        qualified_seed_rows(reserved_facts_manifest, "facts-grounding-v2") if reserved_facts_manifest is not None else ()
    )
    if reserved_facts_manifest is not None and not reserved:
        raise ValueError("The reserved FACTS manifest is empty")
    if facts_breadth:
        if reserved_longbench_manifest is None:
            raise ValueError("FACTS breadth requires the frozen LongBench source manifest")
        reserved = qualified_seed_rows(reserved_longbench_manifest, "longbench-v2")
        families = ("facts-grounding-v2",)
    else:
        families = ("longbench-v2",) if reserved_facts_manifest is not None else REQUEST_TYPES
    for family in families:
        path = legacy / family / "seeds.json"
        original[family] = json.loads(path.read_bytes())
        older = qualified_seed_rows(path, family)
        types = cycle(
            sorted(
                REQUEST_TYPES[family] - {"code repository", "structured data", "dialogue history", "in-context learning"}
            )
        )
        candidates = [
            row
            for source in sources
            if (source / f"{family}.json").exists()
            for row in json.loads((source / f"{family}.json").read_bytes())
        ]
        modern = [
            {**row, "category": kind, "task_type": kind}
            for row, kind in zip(candidates, types, strict=False)
            if row["text_sha256"] in screened
        ]
        extra = longbench_reserve_rows(older, reserve_screens, references) if reserve_screens and references else []
        if facts_breadth:
            pools[family] = balanced_facts_documents(modern)
        else:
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
    parser.add_argument(
        "stage", choices=("inventory", "official", "technical", "allocate", "prepare-l2", "judge-l2", "combine")
    )
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--references", type=StoragePath)
    parser.add_argument("--legacy", type=StoragePath)
    parser.add_argument("--supplement", type=StoragePath, action="append", default=[])
    parser.add_argument("--manifest-output", type=StoragePath)
    parser.add_argument("--reserved-facts-manifest", type=StoragePath)
    parser.add_argument("--reserved-longbench-manifest", type=StoragePath)
    parser.add_argument("--reserve-screen", nargs=2, type=StoragePath, action="append", metavar=("L1", "L2"))
    parser.add_argument("--facts-breadth", action="store_true")
    parser.add_argument("--domain", choices=OFFICIAL_DOMAINS, help="Fetch one publisher independently")
    parser.add_argument("--hosted-teachers", action="store_true", help="Use the hosted DeepSeek and Mistral pair for L2")
    parser.add_argument("--reuse-pair-receipts", type=StoragePath)
    parser.add_argument("--modern-canary", action="store_true", help="Use the screened modern rows for a canary")
    args = parser.parse_args()
    if args.stage == "inventory":
        inventory(args.output)
    elif args.stage == "official":
        inventory_official_documents(args.output, args.domain)
    elif args.stage == "technical":
        inventory_technical_manuals(args.output)
    elif args.stage == "allocate":
        allocate(args.output, facts_breadth=args.facts_breadth, supplements=tuple(args.supplement))
    elif args.stage == "prepare-l2":
        if args.references is None:
            parser.error("L2 preparation requires the reference catalog")
        retrieval(str(args.output / "lexical"), str(args.references))
        prepare_pairs(args.output / "lexical", args.references, args.output / "comparison")
    elif args.stage == "judge-l2":
        comparison = args.output / "comparison"
        asyncio.run(
            compare(comparison, comparison / "pair-receipts", args.reuse_pair_receipts, hosted=args.hosted_teachers)
        )
    else:
        if args.legacy is None:
            parser.error("Combining documents requires the pinned legacy manifests")
        if args.reserve_screen and (
            args.reserved_facts_manifest is None or args.references is None or args.modern_canary
        ):
            parser.error("A reserve screen requires frozen FACTS, a reference catalog and a production refill")
        combine(
            args.output,
            args.legacy,
            args.supplement,
            args.manifest_output or args.output / "manifests",
            modern_canary=args.modern_canary,
            reserved_facts_manifest=args.reserved_facts_manifest,
            reserve_screens=args.reserve_screen,
            facts_breadth=args.facts_breadth,
            reserved_longbench_manifest=args.reserved_longbench_manifest,
            references=args.references,
        )


if __name__ == "__main__":
    main()
