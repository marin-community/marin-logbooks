# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Populate a cluster's own serving cache with one pinned teacher snapshot.

Every CoreWeave cluster resolves the vLLM serving cache to the shared ``marin-us-east-08a`` bucket, so
an rno2a or us-east-02a replica stages 450-780 GiB across regions at boot (500-2700 s measured). A
replica launched with ``--worker-env MARIN_TEMP_PREFIX=s3://<cluster-bucket>/marin`` reads the same
cache from its own region instead. This job fills that region-local cache once, from a CPU node, so
the replicas land on a completed snapshot and ``levanter.model_cache`` reports a cache hit at boot.

It resolves the destination through ``resolve_cached_model_path`` — the same function the replica
calls — so the populated path is by construction the one the replica reads. A second run is a no-op
once the completion marker is present. The snapshot is verified against the Hugging Face file
inventory and a receipt is written next to it.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 12 --memory 32GB \
      --disk 25GB --enable-extra-resources --priority interactive \
      --secret-ref secret/tasks/users/me/hf --egress-policy egress_policy_cluster \
      -e MARIN_TEMP_PREFIX s3://marin-rno2a/marin --no-wait -- \
      python -c "$(cat stage_regional_weights.py)" --repo cyankiwi/GLM-5.3-AWQ-INT4 \
      --pin d56665c74c8d6bf64e96197eb46318b62a38d184 --expect-bucket s3://marin-rno2a
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from huggingface_hub import HfApi
from levanter.model_cache import resolve_cached_model_path
from marin.inference.model_preparation import MODEL_CACHE_PREFIX
from rigging.filesystem.storage_path import StoragePath

CACHE_TTL_DAYS = 14
RECEIPT_ROOT = "marin/users/benfeuer/seedtasks/rollouts-20261222/held_sources"
TEMP_PREFIX_ENV = "MARIN_TEMP_PREFIX"
MAX_VERIFY_WORKERS = 12
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "tiktoken.model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Hugging Face repo id, e.g. cyankiwi/GLM-5.3-AWQ-INT4")
    parser.add_argument("--pin", required=True, help="40-character commit the teacher is pinned to")
    parser.add_argument("--expect-bucket", required=True, help="region bucket the cache must resolve into")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    temp_prefix = os.environ.get(TEMP_PREFIX_ENV, "")
    if not temp_prefix.startswith(args.expect_bucket):
        raise ValueError(
            f"{TEMP_PREFIX_ENV}={temp_prefix!r} must name the target region's bucket {args.expect_bucket!r};"
            " the stage job sets it so the populated path is the one replicas resolve"
        )
    info = HfApi().model_info(args.repo, revision=args.pin, files_metadata=True)
    if info.sha != args.pin:
        raise ValueError(f"{args.repo}@{args.pin} resolves to {info.sha}, not the approved pin")
    if info.private:
        raise ValueError(f"{args.repo} is private; the approved teacher snapshots are public mirrors")
    expected = {item.rfilename: item.size for item in info.siblings if item.rfilename.endswith(".safetensors")}
    if not expected or not all(isinstance(size, int) and size > 0 for size in expected.values()):
        raise ValueError(f"{args.repo}@{args.pin} does not list a complete safetensors inventory")

    upstream = f"{args.repo}@{args.pin}"
    target = resolve_cached_model_path(upstream, cache_ttl_days=CACHE_TTL_DAYS, cache_prefix=MODEL_CACHE_PREFIX)
    if not target.startswith(args.expect_bucket):
        raise ValueError(f"the cache resolved to {target}, outside {args.expect_bucket}")
    print(
        json.dumps(
            {
                "stage_done": target,
                "upstream": upstream,
                "weight_files": len(expected),
                "weight_bytes": sum(expected.values()),
            }
        ),
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=MAX_VERIFY_WORKERS) as pool:
        staged = dict(
            zip(expected, pool.map(lambda name: StoragePath(f"{target}/{name}").size(), expected), strict=True)
        )
    if staged != expected:
        wrong = {name: (expected[name], staged[name]) for name in expected if staged[name] != expected[name]}
        raise ValueError(f"staged snapshot does not match the upstream inventory: {wrong}")

    upstream_files = {item.rfilename for item in info.siblings}
    required = {"config.json"} | {name for name in TOKENIZER_FILES if name in upstream_files}
    missing = sorted(name for name in required if not StoragePath(f"{target}/{name}").exists())
    if missing:
        raise ValueError(f"staged snapshot is missing {missing}")

    result = {
        "status": "complete",
        "target": target,
        "upstream": upstream,
        "weight_files": len(staged),
        "weight_bytes": sum(staged.values()),
        "verified_at": datetime.now(UTC).isoformat(),
    }
    receipt = f"{args.expect_bucket}/{RECEIPT_ROOT}/{args.repo.rsplit('/', 1)[-1]}-{args.pin[:8]}-cache-stage.json"
    StoragePath(receipt).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"receipt": receipt, **result}), flush=True)


if __name__ == "__main__":
    main()
