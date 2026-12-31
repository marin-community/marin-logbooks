# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit all 20 Mochiko ladder scoring jobs (4 rungs x 5 stages) to Iris on cw-us-east-02a (#193)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_mochiko import MOCHIKO_CHECKPOINTS


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Mochiko 4x5 scoring fleet on Iris.")
    parser.add_argument("--s3-user-prefix", required=True, help="CoreWeave S3 user folder name (under marin/users/)")
    parser.add_argument("--target-cluster", default="cw-us-east-02a")
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    parser.add_argument("--skip", action="append", default=[], help="Checkpoint IDs to skip")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    skip = set(args.skip)
    ppl_root = f"s3://marin-us-east-02a/marin/users/{args.s3_user_prefix}/agentic-macro-bpb/v3/perplexity_corpus"
    choices_root = f"s3://marin-us-east-08a/marin/users/{args.s3_user_prefix}/agentic-macro-bpb/v2"
    out_root = f"s3://marin-us-east-02a/marin/users/{args.s3_user_prefix}/agentic-macro-bpb/v5_mochiko/scores"

    submitted: list[str] = []
    for ckpt_id in sorted(MOCHIKO_CHECKPOINTS.keys()):
        if ckpt_id in skip:
            continue
        job_name = f"amb193-{ckpt_id}"
        cmd = [
            "uv",
            "run",
            "iris",
            "--cluster=marin",
            "job",
            "run",
            "--no-wait",
            "--job-name",
            job_name,
            "--target-cluster",
            args.target_cluster,
            "--priority",
            args.priority.upper(),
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
            f"Score {ckpt_id} on Paloma, Uncheatable, and C10_plain (#193)",
            "--secret-behavior",
            "isolate",
            "--secret-ref",
            "secret/tasks/users/me/hf",
            "--",
            "uv",
            "run",
            "python",
            "logbooks/193-agentic-macro-bpb/scripts/score_mochiko.py",
            "--checkpoint-id",
            ckpt_id,
            "--target-cluster",
            args.target_cluster,
            "--ppl-corpus-root",
            ppl_root,
            "--choices-dataset-root",
            choices_root,
            "--output-path",
            f"{out_root}/{ckpt_id}.json",
            "--priority",
            args.priority,
            "--concurrency",
            str(args.concurrency),
        ]
        if args.dry_run:
            print("DRY_RUN:", " ".join(cmd))
            continue
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"FAILED_SUBMIT {ckpt_id}: {res.stderr[-400:]}", flush=True)
        else:
            last = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("/")]
            jid = last[-1] if last else job_name
            submitted.append(jid)
            print(f"SUBMITTED {ckpt_id} -> {jid}", flush=True)
        time.sleep(0.5)

    print(f"TOTAL_SUBMITTED: {len(submitted)}")


if __name__ == "__main__":
    main()
