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
from itertools import cycle
from urllib.parse import urlsplit

from huggingface_hub import HfApi, HfFileSystem
from iris.cluster.client.job_info import get_job_info
from decon_variants import retrieval
from p1_decon import compare
from p1_document_registry import document_assignments
from p1_documents import REQUEST_TYPES
from p1_long_seed_l2 import prepare as prepare_pairs
from p1_seeds import qualified_seed_rows
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

REPOSITORY = "common-pile/usgpo_filtered"
REVISION = "b150cc2"
TOKENIZER = "marin-community/marin-tokenizer"
MAX_PER_STRATUM = 24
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
    files = HfApi(token=False).list_repo_files(REPOSITORY, repo_type="dataset", revision=REVISION)
    shards = [f"datasets/{REPOSITORY}@{REVISION}/{name}" for name in sorted(files) if name.endswith(".json.gz")]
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
                        "source_revision": f"{REPOSITORY}@{REVISION}",
                        "license": "public-domain",
                        "license_receipt": f"https://huggingface.co/datasets/{REPOSITORY}/tree/{REVISION}",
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


def combine(output: StoragePath, legacy: StoragePath) -> None:
    """Join independently screened modern rows to the pinned legacy population."""
    modern_seal_path = output / "comparison/screened-seeds.json"
    modern_seal = json.loads(modern_seal_path.read_bytes())
    screened = {
        row["excerpt_sha256"] for row in modern_seal["rows"]
        if not row["l1_flag"] and row["l2_verdict"] == "INDEPENDENT"
    }
    pools = {}
    original = {}
    for family in REQUEST_TYPES:
        path = legacy / family / "seeds.json"
        original[family] = json.loads(path.read_bytes())
        older = qualified_seed_rows(path, family)
        types = cycle(sorted(REQUEST_TYPES[family] - {"code repository", "structured data", "dialogue history", "in-context learning"}))
        modern = [
            {**row, "category": kind, "task_type": kind}
            for row, kind in zip(json.loads((output / f"{family}.json").read_bytes()), types)
            if row["text_sha256"] in screened
        ]
        pools[family] = [*modern, *older]
    for family, rows in document_assignments(pools).items():
        if len(rows) < 50:
            raise ValueError(f"{family} has too few disjoint qualified documents: {len(rows)}")
        qualification = original[family]["qualification"]
        document = {
            "qualification": {
                **qualification,
                "category_quotas": dict(Counter(row["category"] for row in rows)),
                "eval_decontamination_receipt": {
                    "legacy": qualification["eval_decontamination_receipt"],
                    "modern": str(modern_seal_path),
                },
            },
            "rows": [{key: value for key, value in row.items() if key != "seed_qualification"} for row in rows],
        }
        (output / "manifests" / family / "seeds.json").write_text(json.dumps(document, ensure_ascii=False))
        print("P1_MODERN_DOCUMENT_MANIFEST", family, len(rows), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "allocate", "prepare-l2", "judge-l2", "combine"))
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--references", type=StoragePath)
    parser.add_argument("--legacy", type=StoragePath)
    args = parser.parse_args()
    if args.stage == "inventory":
        inventory(args.output)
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
        combine(args.output, args.legacy)


if __name__ == "__main__":
    main()
