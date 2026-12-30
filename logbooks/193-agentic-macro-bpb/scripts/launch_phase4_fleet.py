# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch Phase 4 GPU scoring jobs and register watchdog entries (#193 / COORD-1820)."""

from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys

import yaml

CLUSTER_BUCKETS = {
    "cw-rno2a": "s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb",
    "cw-us-east-08a": "s3://marin-us-east-08a/marin/users/benfeuer/agentic-macro-bpb",
}

# (model_name, checkpoint_id_to_resolve, cluster, include_v2)
PHASE4_JOBS: list[tuple[str, str, str, bool]] = [
    # Held-out multi-step Mochi RL sequence (also score v2 so 2a/2b test zero-shot!)
    ("big-mochi-rl-step105", "big-mochi-rl-step105", "cw-us-east-08a", True),
    ("big-mochi-rl-step150", "big-mochi-rl-step150", "cw-us-east-08a", True),
    ("big-mochi-rl-step200", "big-mochi-rl-step200", "cw-us-east-08a", True),
    # Existing Mochi SFT + RL arms
    ("mochi-sft-400407", "mochi-sft-400407", "cw-us-east-08a", False),
    ("mochi-launch28", "mochi-launch28", "cw-us-east-08a", False),
    ("mochi-105-control", "mochi-105-control", "cw-us-east-08a", False),
    ("mochi-launch27", "mochi-launch27", "cw-us-east-08a", False),
    # Snowball RL sequence + repeat-serve null control
    ("snowball-v0.1", "snowball-v0.1", "cw-rno2a", False),
    ("snowball-arm-a", "snowball-arm-a", "cw-rno2a", False),
    ("snowball-v0.2", "snowball-v0.2", "cw-rno2a", False),
    ("snowball-v0.2-repeat", "snowball-v0.2", "cw-rno2a", False),
]


def register_watchdog_entries(new_entries: list[dict], registry_path: Path) -> None:
    if not registry_path.exists():
        print(f"WARN: watchdog registry not found at {registry_path}", file=sys.stderr)
        return
    lock_path = registry_path.with_suffix(".lock")
    with open(lock_path, "a+") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            data = yaml.safe_load(registry_path.read_text()) or {}
            entries = data.setdefault("entries", [])
            existing_ids = {e.get("id") for e in entries if isinstance(e, dict)}
            added = 0
            for e in new_entries:
                if e["id"] not in existing_ids:
                    entries.append(e)
                    existing_ids.add(e["id"])
                    added += 1
            if added:
                registry_path.write_text(yaml.safe_dump(data, sort_keys=False))
                print(f"Registered {added} new entries in {registry_path}")
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Phase 4 GPU scoring fleet (#193).")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--banks", nargs="+", default=["bigbank", "onpolicy_choice", "onpolicy_group"])
    parser.add_argument("--suffix", default="")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--owner-session", default=None, help="Optional local watchdog owner identifier")
    parser.add_argument("--watchdog-registry", type=Path, default=None, help="Optional local watchdog registry YAML path")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    want = set(args.models) if args.models else None
    wd_entries = []
    for model_name, ckpt_id, cluster, include_v2 in PHASE4_JOBS:
        if want is not None and model_name not in want:
            continue
        bucket = CLUSTER_BUCKETS[cluster]
        slug = model_name.replace(".", "-")
        job_name = f"amb193-p4-score-{slug}{args.suffix}"

        bank_args: list[str] = []
        if include_v2:
            bank_args += ["--bank", f"v2={bucket}/v2={bucket}/v2/scores/{model_name}.json"]
        for b in args.banks:
            bank_args += ["--bank", f"{b}={bucket}/v4/{b}={bucket}/v4/scores/{b}/{model_name}.json"]

        cmd = [
            "uv",
            "run",
            "iris",
            "--cluster=marin",
            "job",
            "run",
            "--job-name",
            job_name,
            "--target-cluster",
            cluster,
            "--priority",
            "interactive",
            "--enable-extra-resources",
            "--cpu",
            "2",
            "--memory",
            "8g",
            "--disk",
            "16g",
            "--tracking-category",
            "evaluation",
            "--tracking-gh-issue",
            "https://github.com/marin-community/marin-logbooks/issues/193",
            "--description",
            f"Phase 4 RL resolution scoring ({model_name}) on {cluster} (#193 COORD-1820)",
            "--secret-behavior",
            "isolate",
            "--secret-ref",
            "secret/tasks/users/me/hf",
            "--no-wait",
            "--",
            "uv",
            "run",
            "python",
            "logbooks/193-agentic-macro-bpb/scripts/score_phase4_banks.py",
            "--checkpoint-id",
            ckpt_id,
            "--model-name",
            model_name,
            "--target-cluster",
            cluster,
            "--priority",
            "interactive",
            "--concurrency",
            str(args.concurrency),
            "--skip-existing",
            *bank_args,
        ]
        print(f"  {job_name:44s} cluster={cluster:14s} include_v2={include_v2}")
        if not args.dry_run:
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print("    submitted:", res.stdout.strip().splitlines()[-1] if res.stdout.strip() else "ok")
            if args.owner_session and args.watchdog_registry:
                wd_entries.append(
                    {
                        "id": job_name,
                        "owner": args.owner_session,
                        "description": f"#193 Phase 4 GPU scoring: {model_name} ({cluster})",
                        "stall_threshold_minutes": 90,
                        "iris": {"cluster": "marin", "job": f"/benfeuer/{job_name}"},
                        "probe": {"type": "iris_task_states", "cluster": "marin", "job": f"/benfeuer/{job_name}"},
                    }
                )

    if wd_entries and not args.dry_run and args.watchdog_registry:
        register_watchdog_entries(wd_entries, args.watchdog_registry)


if __name__ == "__main__":
    main()
