# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count Phase 2 episodes from the uploaded parquet shards, in-region.

The per-environment manifest is rewritten by every shard upload, so two roots
writing the same environment can clobber each other's episode count and the
number moves backwards. Shard files are append-only, so summing their row counts
is the durable measure; the manifest is only a fallback when no shard is listed.
"""

import argparse
import json

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from rigging.secrets import get_secret, require_secret

ENVS = (
    "data_analysis_env",
    "finqa_env",
    "ortools_env",
    "sql_optim_env",
    "calendar_env",
    "agent_world_model_env",
    "kernrl-a",
    "kernrl-b",
)


def shard_rows(repo: str, prefix: str, env: str, token: str) -> int:
    files = [
        name
        for name in list_repo_files(repo, repo_type="dataset", token=token)
        if name.startswith(f"{prefix}/{env}/part-") and name.endswith(".parquet")
    ]
    rows = 0
    for name in files:
        path = hf_hub_download(repo, name, repo_type="dataset", token=token)
        rows += pq.ParquetFile(path).metadata.num_rows
    return rows


def kernrl_rows(repo: str, prefix: str, half: str, token: str) -> int:
    """Rows for one kernrl half, using the shard name's episode range.

    Both halves write into the same ``kernrl/`` directory and are named
    ``part-<start>-<count>.parquet``, so the half is decided by the start index
    and the size by the file's own row count. Reading a column instead is
    unreliable: these shards do not always carry ``episode_index``.
    """

    low, high = (0, 2500) if half == "kernrl-a" else (2500, 5000)
    files = [
        name
        for name in list_repo_files(repo, repo_type="dataset", token=token)
        if name.startswith(f"{prefix}/kernrl/part-") and name.endswith(".parquet")
    ]
    rows = 0
    for name in files:
        stem = name.rsplit("/", 1)[-1].removeprefix("part-").removesuffix(".parquet")
        try:
            shard_start = int(stem.split("-")[0])
        except ValueError:
            continue
        if not low <= shard_start < high:
            continue
        try:
            path = hf_hub_download(repo, name, repo_type="dataset", token=token)
            rows += pq.ParquetFile(path).metadata.num_rows
        except Exception:
            continue
    return rows


def manifest_episodes(repo: str, prefix: str, env: str, token: str) -> int:
    try:
        path = hf_hub_download(repo, f"{prefix}/manifest-{env}.json", repo_type="dataset", token=token)
    except Exception:
        return 0
    return int(json.load(open(path)).get("episodes", 0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="open-athena/openenv-bringup-glm53-20261218")
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    token = get_secret("HF_TOKEN") or require_secret("HF_WRITE_TOKEN")
    total = 0
    for env in ENVS:
        if env.startswith("kernrl"):
            # The two halves share one shard directory and the shard names do not
            # separate them reliably, so the per-half manifest is the only
            # per-half record; it is written by the root that owns that half.
            rows = manifest_episodes(args.repo, args.prefix, env, token)
            source = "manifest"
        else:
            rows = shard_rows(args.repo, args.prefix, env, token)
            source = "shards"
        if rows == 0:
            rows = manifest_episodes(args.repo, args.prefix, env, token)
            source = "manifest"
        total += rows
        print(json.dumps({"env": env, "episodes": rows, "source": source}), flush=True)
    print(json.dumps({"total": total}), flush=True)


if __name__ == "__main__":
    main()
