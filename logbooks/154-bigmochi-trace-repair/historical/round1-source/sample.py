# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draw a stratified spot-check sample from assembled records and emit it for local review.

The sample is written to object storage and printed as base64 chunks of a tar.gz so it can be decoded on
the workstation; the review folder receives one readable Markdown file per trace plus a manifest.
"""

import argparse
import base64
import gzip
import hashlib
import io
import json
import logging
import random
import tarfile
from collections import defaultdict
from typing import Any

from experiments.bigmochi_trace_repair import common

logger = logging.getLogger(__name__)

EMIT_CHUNK = 4000


def assembled(family: str, version: str) -> list[dict[str, Any]]:
    url = f"{common.OUTPUT}/assembled/{version}/{family}.jsonl.gz"
    if not common.StoragePath(url).isfile():
        return []
    with common.StoragePath(url).open("rb") as handle:
        rows = [json.loads(line) for line in gzip.decompress(handle.read()).decode().splitlines() if line.strip()]
    clean = []
    for row in rows:
        if row.get("assembly") != "joined" or (row.get("grade") or {}).get("reward") != 1.0:
            continue
        text = row.get("trace_text") or ""
        if any(marker in text for marker in ("start_think", "end_think", "thinking>")):
            continue
        clean.append(row)
    return clean


def readme(row: dict[str, Any]) -> str:
    grade = row.get("grade") or {}
    cut = row.get("cut") or {}
    return "\n".join(
        [
            f"# {row['task_id']}",
            "",
            f"- family: {row['family']}",
            f"- original attempt: run {row['run']} step {row['step']} attempt {row['attempt_id']} rollout {row['rollout_id']}",
            f"- original reward: {row['original']['reward']} ({row['original']['failure_kind']}, stop {row['original']['stop_reason']})",
            f"- cut: assistant turn {cut['turn']}, token offset {cut['token_offset']} of that turn",
            f"- failure type: {cut['failure_type']}",
            f"- retries used: {row.get('retries_used')}",
            f"- grader: {grade.get('status')} reward {grade.get('reward')}",
            f"- new tokens start at {row['new_token_start']} (kept tokens)",
            f"- kept tokens {len(row['prompt_token_ids'])}, new tokens {len(row['response_token_ids'])}",
            "",
            "## Locate note",
            "",
            f"- quote: {cut['quote']}",
            f"- analysis: {cut['analysis']}",
            "",
            "## Repaired trace",
            "",
            "```",
            row["trace_text"],
            "```",
            "",
        ]
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[sample] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="block1")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--round", default="block-01-round-01")
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for family in (
        "calibforge",
        "polaris",
        "reasoning_gym",
        "ifeval",
        "stem_mcqa_rima",
        "swe_rebench",
        "if_calendar",
        "taskforge",
        "structural",
    ):
        for row in assembled(family, args.version):
            by_family[family].append(row)
    total = sum(len(rows) for rows in by_family.values())
    logger.info(
        "passing records by family: %s total=%d", {family: len(rows) for family, rows in by_family.items()}, total
    )
    if total < args.count:
        raise SystemExit(f"only {total} passing records; need {args.count}")
    rng = random.Random(args.seed)
    for rows in by_family.values():
        rng.shuffle(rows)
    quota = {family: max(1, round(args.count * len(rows) / total)) for family, rows in by_family.items() if rows}
    while sum(quota.values()) > args.count:
        family = max(quota, key=lambda key: quota[key])
        quota[family] -= 1
    while sum(quota.values()) < args.count:
        family = min(quota, key=lambda key: quota[key] / len(by_family[key]))
        quota[family] += 1
    sample: list[dict[str, Any]] = []
    for family, count in quota.items():
        rows = by_family[family]
        picked: list[dict[str, Any]] = []
        used_tasks: set[str] = set()
        for row in rows:
            if len(picked) >= count:
                break
            if row["task_id"] in used_tasks:
                continue
            used_tasks.add(row["task_id"])
            picked.append(row)
        for row in rows:
            if len(picked) >= count:
                break
            if row not in picked:
                picked.append(row)
        sample.extend(picked)
    rng.shuffle(sample)
    logger.info("sample=%d quota=%s", len(sample), quota)

    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for index, row in enumerate(sample):
            name = f"{index:03d}-{row['family']}-{row['rollout_id'][:12]}.md"
            data = readme(row).encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        manifest = {
            "round": args.round,
            "version": args.version,
            "count": len(sample),
            "by_family": dict(quota),
            "rows": [
                {
                    "file": f"{index:03d}-{row['family']}-{row['rollout_id'][:12]}.md",
                    "task_id": row["task_id"],
                    "family": row["family"],
                    "rollout_id": row["rollout_id"],
                    "attempt_id": row["attempt_id"],
                    "retries_used": row.get("retries_used"),
                    "reward": (row.get("grade") or {}).get("reward"),
                }
                for index, row in enumerate(sample)
            ],
        }
        payload = json.dumps(manifest, indent=1).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    blob = archive.getvalue()
    digest = hashlib.sha256(blob).hexdigest()
    target = f"{common.OUTPUT}/spotcheck/{args.round}/sample.tar.gz"
    common.StoragePath(target).write_bytes(blob)
    logger.info("wrote %s bytes=%d sha256=%s", target, len(blob), digest)
    encoded = base64.b64encode(blob).decode()
    print(f"FILE sample.tar.gz BYTES {len(blob)} SHA256 {digest}", flush=True)
    for index in range(0, len(encoded), EMIT_CHUNK):
        print(f"CHUNK{index // EMIT_CHUNK:05d} {encoded[index : index + EMIT_CHUNK]}", flush=True)
    print("EMIT DONE sample.tar.gz", flush=True)


if __name__ == "__main__":
    main()
