# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage revision-pinned, licensed modern documents for long-context qualification."""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from urllib.parse import urlsplit

from huggingface_hub import HfApi, HfFileSystem
from iris.cluster.client.job_info import get_job_info
from p1_document_registry import document_assignments
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

REPOSITORY = "common-pile/usgpo_filtered"
REVISION = "b150cc2"
TOKENIZER = "marin-community/marin-tokenizer"
MAX_PER_STRATUM = 24
DOMAINS = {
    "finance": re.compile(r"\b(?:economic report|budget (?:summary|overview)|financial statements|consumer finance)\b", re.I),
    "healthcare": re.compile(r"\b(?:health insurance enrollment|health expenditures|healthcare workforce|community health needs)\b", re.I),
    "manuals": re.compile(r"\b(?:records management handbook|tax (?:filing )?guide|accessibility handbook|transit planning guide)\b", re.I),
    "technology": re.compile(r"\b(?:digital accessibility|weather observation|data catalog|earth observation|renewable electricity)\b", re.I),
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
    for family, rows in assigned.items():
        (output / f"{family}.json").write_text(json.dumps(rows, ensure_ascii=False))
        print("P1_MODERN_DOCUMENT_POOL", family, len(rows), Counter(row["document_domain"] for row in rows), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "allocate"))
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    if args.stage == "inventory":
        inventory(args.output)
    else:
        allocate(args.output)


if __name__ == "__main__":
    main()
