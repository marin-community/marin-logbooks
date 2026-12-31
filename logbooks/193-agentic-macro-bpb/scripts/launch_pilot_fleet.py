# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit COORD-1930-USER-pilotgo scoring waves on Iris with watchdog registration (#193).

Waves:
  - wave1  : 12 H100 jobs (~5.5 H100-hr):
               * qwen3.8-27b (a1_judge,chained,b1,b2)
               * muse-glimmer-30b, nvidia-nemotron-3.5-super-vl-120b-a12b-bf16 (chained,b1,b2)
               * 4 Mochiko SFT rungs d512-d1536 (chained,b1,b2)
               * 5 Snowball full-23 checkpoints (gpqa_hinted,b1,b2)
  - wave2a : 8 GB200 jobs (~17 GB200-hr):
               * 4 Mochi checkpoints (COMBINED chained,b1,b2,gpqa_hinted in one session each)
               * 4 fast GB200 frontier models: inkling-2-small, glm-5.3-flash,
                 beam-1.0-501b-a23b-nvfp4, k2-horizon-375b-a23b (chained,b1,b2)
  - wave2b : 1 GB200 job (~4.5 GB200-hr):
               * mistral-large-4-1t-a52b (chained,b1,b2)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTSIDE_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase2_outside_models.json"

CLUSTER_BUCKET_HOST = {
    "cw-rno2a": "marin-rno2a",
    "cw-us-west-01a": "marin-rno2a",
    "cw-us-east-08a": "marin-us-east-08a",
    "cw-us-east-02a": "marin-us-east-02a",
}

PILOT_SPECS: list[dict[str, str]] = [
    # Wave 1 — H100 cheap models + A1 judge calibration (~5.5 H100-hr)
    {"wave": "wave1", "model_id": "qwen3.8-27b", "kind": "external", "cluster": "cw-rno2a", "tracks": "a1_judge,chained,b1,b2"},
    {"wave": "wave1", "model_id": "muse-glimmer-30b", "kind": "external", "cluster": "cw-rno2a", "tracks": "chained,b1,b2"},
    {"wave": "wave1", "model_id": "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16", "kind": "external", "cluster": "cw-rno2a", "tracks": "chained,b1,b2"},
    {"wave": "wave1", "model_id": "mochiko-d512-sft", "kind": "mochiko", "cluster": "cw-us-east-02a", "tracks": "chained,b1,b2"},
    {"wave": "wave1", "model_id": "mochiko-d768-sft", "kind": "mochiko", "cluster": "cw-us-east-02a", "tracks": "chained,b1,b2"},
    {"wave": "wave1", "model_id": "mochiko-d1024-sft", "kind": "mochiko", "cluster": "cw-us-east-02a", "tracks": "chained,b1,b2"},
    {"wave": "wave1", "model_id": "mochiko-d1536-sft", "kind": "mochiko", "cluster": "cw-us-east-02a", "tracks": "chained,b1,b2"},
    {"wave": "wave1", "model_id": "snowball-0921-sft", "kind": "marin", "cluster": "cw-rno2a", "tracks": "gpqa_hinted,b1,b2"},
    {"wave": "wave1", "model_id": "snowball-1005-sft", "kind": "marin", "cluster": "cw-rno2a", "tracks": "gpqa_hinted,b1,b2"},
    {"wave": "wave1", "model_id": "snowball-v0.1", "kind": "marin", "cluster": "cw-rno2a", "tracks": "gpqa_hinted,b1,b2"},
    {"wave": "wave1", "model_id": "snowball-arm-a", "kind": "marin", "cluster": "cw-rno2a", "tracks": "gpqa_hinted,b1,b2"},
    {"wave": "wave1", "model_id": "snowball-v0.2", "kind": "marin", "cluster": "cw-rno2a", "tracks": "gpqa_hinted,b1,b2"},
    # Wave 2a — Mochi (combined Part 2+3) + 4 fast GB200 frontier (~17 GB200-hr)
    {"wave": "wave2a", "model_id": "mochi-sft-400407", "kind": "marin", "cluster": "cw-us-east-08a", "tracks": "chained,b1,b2,gpqa_hinted"},
    {"wave": "wave2a", "model_id": "mochi-launch28", "kind": "marin", "cluster": "cw-us-east-08a", "tracks": "chained,b1,b2,gpqa_hinted"},
    {"wave": "wave2a", "model_id": "mochi-launch27", "kind": "marin", "cluster": "cw-us-east-08a", "tracks": "chained,b1,b2,gpqa_hinted"},
    {"wave": "wave2a", "model_id": "mochi-sft2-404731", "kind": "marin", "cluster": "cw-us-east-08a", "tracks": "chained,b1,b2,gpqa_hinted"},
    {"wave": "wave2a", "model_id": "inkling-2-small", "kind": "external", "cluster": "cw-us-east-08a", "tracks": "chained,b1,b2"},
    {"wave": "wave2a", "model_id": "glm-5.3-flash", "kind": "external", "cluster": "cw-us-east-08a", "tracks": "chained,b1,b2"},
    {"wave": "wave2a", "model_id": "beam-1.0-501b-a23b-nvfp4", "kind": "external", "cluster": "cw-us-east-08a", "tracks": "chained,b1,b2"},
    {"wave": "wave2a", "model_id": "k2-horizon-375b-a23b", "kind": "external", "cluster": "cw-us-east-08a", "tracks": "chained,b1,b2"},
    # Wave 2b — Mistral-Large-4-1T (~4.5 GB200-hr, gated on measured cumulative budget < 33 GPU-hr)
    {"wave": "wave2b", "model_id": "mistral-large-4-1t-a52b", "kind": "external", "cluster": "cw-us-east-08a", "tracks": "chained,b1,b2"},
]


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:44]


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit COORD-1930 pilot jobs to Iris.")
    parser.add_argument("--wave", required=True, choices=("wave1", "wave2a", "wave2b", "all"))
    parser.add_argument("--s3-user-prefix", required=True, help="CoreWeave S3 user folder name (under marin/users/)")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model_ids")
    parser.add_argument("--suffix", default="", help="Optional job-name suffix e.g. -v2")
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--watchdog-script", type=Path, default=None, help="Optional path to local register_watchdog.py")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    outside = {m["id"]: m for m in json.loads(OUTSIDE_JSON.read_text())["models"]}
    selected = [s for s in PILOT_SPECS if args.wave == "all" or s["wave"] == args.wave]
    if args.models:
        want = set(args.models)
        selected = [s for s in selected if s["model_id"] in want]

    print(f"Prepared {len(selected)} pilot jobs (wave={args.wave}):")
    submitted = 0
    for spec in selected:
        mid = spec["model_id"]
        kind = spec["kind"]
        cluster = spec["cluster"]
        tracks = spec["tracks"]
        bucket = f"s3://{CLUSTER_BUCKET_HOST[cluster]}/marin/users/{args.s3_user_prefix}/agentic-macro-bpb"
        data_root = f"{bucket}/v6_pilot/data"
        # Write all scores to marin-rno2a canonical output root? No — stay strictly in-region!
        # analyze_pilot.py reads from all 3 regional buckets (each score JSON is ~10 KB).
        out_path = f"{bucket}/v6_pilot/scores/{mid}.json"
        job_name = f"amb193-p6-{slugify(mid)}{args.suffix}"

        scorer_args = [
            "--model-kind", kind,
            "--model-id", mid,
            "--target-cluster", cluster,
            "--pilot-data-root", data_root,
            "--output-path", out_path,
            "--tracks", tracks,
            "--priority", args.priority,
            "--concurrency", str(args.concurrency),
            "--s3-user-prefix", args.s3_user_prefix,
        ]
        if kind == "external":
            meta = outside[mid]
            scorer_args += ["--model-yaml", meta["yaml_path"]]
            if meta.get("vllm_release_path"):
                scorer_args += ["--vllm-release-path", meta["vllm_release_path"]]

        cmd = [
            "uv", "run", "iris", "--cluster=marin", "job", "run",
            "--no-wait",
            "--job-name", job_name,
            "--target-cluster", cluster,
            "--priority", args.priority.upper(),
            "--enable-extra-resources",
            "--cpu", "2", "--memory", "8g", "--disk", "16g",
            "--tracking-category", "evaluation",
            "--tracking-gh-issue", "https://github.com/marin-community/marin-logbooks/issues/193",
            "--description", f"COORD-1930 pilot ({tracks}) for {mid} (#193)",
            "--secret-behavior", "isolate",
            "--secret-ref", "secret/tasks/users/me/hf",
            "--",
            "uv", "run", "python", "logbooks/193-agentic-macro-bpb/scripts/score_pilot.py",
            *scorer_args,
        ]
        print(f"  {job_name:52s} cluster={cluster:14s} tracks={tracks}")
        if args.dry_run:
            continue

        if args.watchdog_script and args.watchdog_script.exists():
            stall = 45 if "mistral-large-4" in mid or kind == "marin" else 30
            subprocess.run(
                [sys.executable, str(args.watchdog_script), job_name, f"#193 COORD-1930 pilot ({tracks}): {mid}", "--stall", str(stall)],
                check=True,
            )

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"    FAILED_SUBMIT {mid}: {res.stderr[-400:]}", flush=True)
        else:
            last = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("/")]
            print(f"    submitted: {last[-1] if last else job_name}", flush=True)
            submitted += 1
        time.sleep(0.4)

    print(f"TOTAL_SUBMITTED: {submitted}")


if __name__ == "__main__":
    main()
