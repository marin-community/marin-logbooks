# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal Phase 2: per model x environment row counts, shard hashes, manifests.

Counts come from the uploaded parquet shards, not from the per-environment
manifests, because those are rewritten by every upload and can be clobbered by a
concurrent root. Writes one manifest per model plus a dataset README and uploads
them to the private dataset.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, list_repo_files
from rigging.secrets import get_secret, require_secret

MODELS = {
    "glm-5.3-flash": "phase2/glm-5.3-flash",
    "deepseek-v4.1-flash-1214": "phase2/deepseek-v4.1-flash-1214",
    "inkling-2-small-h100": "phase2/inkling-2-small-h100",
}
TARGETS = {
    "data_analysis_env": 5000,
    "finqa_env": 5000,
    "ortools_env": 5000,
    "sql_optim_env": 5000,
    "calendar_env": 5000,
    "agent_world_model_env": 5000,
    "kernrl": 5000,
    "kernrl-a": 2500,
    "kernrl-b": 2500,
}


def shard_stats(repo: str, name: str, token: str) -> tuple[int, str, int]:
    path = hf_hub_download(repo, name, repo_type="dataset", token=token)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    rows = pq.ParquetFile(path).metadata.num_rows
    return rows, digest.hexdigest(), len(open(path, "rb").read())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="open-athena/openenv-bringup-glm53-20261218")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    token = get_secret("HF_TOKEN") or require_secret("HF_WRITE_TOKEN")
    api = HfApi(token=token)

    all_files = list_repo_files(args.repo, repo_type="dataset", token=token)
    sealed: dict[str, dict] = {}
    for model, prefix in MODELS.items():
        envs: dict[str, dict] = {}
        for name in sorted(all_files):
            if not name.startswith(f"{prefix}/") or not name.endswith(".parquet"):
                continue
            env = name.split("/")[2]
            rows, digest, size = shard_stats(args.repo, name, token)
            env_entry = envs.setdefault(env, {"rows": 0, "shards": 0, "sha256": {}, "bytes": 0})
            env_entry["rows"] += rows
            env_entry["shards"] += 1
            env_entry["bytes"] += size
            env_entry["sha256"][name] = digest
        total = sum(entry["rows"] for entry in envs.values())
        shortfalls = {
            env: TARGETS.get(env, 0) - entry["rows"]
            for env, entry in envs.items()
            if TARGETS.get(env, 0) - entry["rows"] > 0
        }
        sealed[model] = {
            "model": model,
            "prefix": prefix,
            "envs": envs,
            "total_rows": total,
            "shortfalls_vs_target": shortfalls,
        }
        print(json.dumps({"model": model, "total_rows": total, "shortfalls": shortfalls}), flush=True)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": args.repo,
        "counting": "parquet rows per uploaded shard; per-environment manifests are not authoritative",
        "sealed_early": "Phase 2 was sealed early by user decision on 2026-12-22; environments below target were not topped up",
        "models": sealed,
    }
    if args.dry_run:
        print(json.dumps(payload)[:2000])
        return

    local = "/tmp/phase2-seal.json"
    with open(local, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    api.upload_file(
        path_or_fileobj=local,
        path_in_repo="phase2/phase2-seal-manifest.json",
        repo_id=args.repo,
        repo_type="dataset",
        token=token,
    )
    print("uploaded phase2/phase2-seal-manifest.json")
    for model, entry in sealed.items():
        path = f"/tmp/manifest-{model}.json"
        with open(path, "w") as handle:
            json.dump(entry, handle, indent=2, sort_keys=True)
        api.upload_file(
            path_or_fileobj=path,
            path_in_repo=f"{entry['prefix']}/seal-manifest.json",
            repo_id=args.repo,
            repo_type="dataset",
            token=token,
        )
        print(f"uploaded {entry['prefix']}/seal-manifest.json")


if __name__ == "__main__":
    main()
