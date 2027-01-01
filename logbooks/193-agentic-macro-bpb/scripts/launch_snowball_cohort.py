# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch stratified Snowball cohort scoring waves on Iris with watchdog registration (#193 COORD-0755)."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WATCHDOG_REGISTRY = Path.home() / "Documents/experiments/active/job-watchdog/registry.yaml"
WATCHDOG_VALIDATOR = Path.home() / ".local/bin/watchdog-registry-validate"


def cluster_meta(user: str) -> dict[str, dict[str, str]]:
    a3_tasks = f"s3://marin-us-east-02a/users/{user}/amb193/v7_round2/a3_20/a3_verified_tasks.json"
    return {
        "cw-rno2a": {
            "region": "RNO2A",
            "choices_root": f"s3://marin-rno2a/marin/users/{user}/agentic-macro-bpb/v2",
            "a3_tasks": a3_tasks,
        },
        "cw-us-west-01a": {
            "region": "US-WEST-01A",
            "choices_root": f"s3://marin-rno2a/marin/users/{user}/agentic-macro-bpb/v2",
            "a3_tasks": a3_tasks,
        },
        "cw-us-east-02a": {
            "region": "US-EAST-02A",
            "choices_root": f"s3://marin-us-east-02a/marin/users/{user}/agentic-macro-bpb/v2",
            "a3_tasks": a3_tasks,
        },
    }

# (short_id, wave, run_gpqa, run_a3)
# Excludes 5 Snowballs already fully scored across Phase 2/3 + Round 2 A3 + EvalDash GPQA-D
# (sb-dk-0921, sb-dk-1005, sb-v0.1, sb-arm-a, sb-v0.2); they are joined directly in analysis.
WAVE_PLAN: list[tuple[str, str, bool, bool]] = [
    # Wave 1a-1d: Stratum 1 (no_agentic, L0 — 15 models, all need GPQA-D + A3 + C10)
    ("sb-27t-s1-wildchat", "w1a", True, True),
    ("sb-27t-s2-thinking", "w1a", True, True),
    ("sb-57t-s1-chat", "w1a", True, True),
    ("sb-57t-s2-thinking", "w1a", True, True),
    ("sb-math-e2-unreg", "w1b", True, True),
    ("sb-math-e6-repaired", "w1b", True, True),
    ("sb-math-e6-repro", "w1b", True, True),
    ("sb-math-hero-v3g", "w1b", True, True),
    ("sb-math-hero-v3i", "w1c", True, True),
    ("sb-math-e11-dapo", "w1c", True, True),
    ("sb-math-e12-grpo", "w1c", True, True),
    ("sb-math-e14-dapo17k", "w1c", True, True),
    ("sb-math-e15-rep", "w1d", True, True),
    ("sb-math-e17a", "w1d", True, True),
    ("sb-math-e17f", "w1d", True, True),
    # Wave 2a-2c: Stratum 2 (mixed_chat_nonagentic_rlvr, L1 — 10 models)
    ("sb-10t-rlvr-step92", "w2a", False, True),
    ("sb-10t-rlvr2-step146", "w2a", False, True),
    ("sb-crux-expert-e", "w2a", True, True),
    ("sb-crux-rs-sft", "w2a", False, True),
    ("sb-crux-opd", "w2b", False, True),
    ("sb-mmlupro-e2", "w2b", True, True),
    ("sb-mixed-rs-sft", "w2b", False, True),
    ("sb-mopd-step100", "w2b", False, True),
    ("sb-glm53-rlvr-sft", "w2c", False, True),
    ("sb-mix-v4-think", "w2c", False, True),
    # Wave 3a-3c: Stratum 3 (agentic_sft, L2 — 9 remaining; sb-dk-0921 & sb-dk-1005 already complete)
    ("sb-27t-s3-opencode", "w3a", True, True),
    ("sb-57t-s3-opencode", "w3a", True, True),
    ("sb-57t-s3-terminal", "w3a", True, True),
    ("sb-relay-acont", "w3a", False, True),
    ("sb-relay-allkimi", "w3b", False, True),
    ("sb-dk-repro-222", "w3b", False, True),
    ("sb-dk-repro-1024", "w3b", False, True),
    ("sb-dk-repro-2048", "w3b", False, True),
    ("sb-plateau-swe10", "w3c", False, True),
    # Wave 4a-4d: Stratum 4 (agentic_rl_merge, L3 — 16 remaining; v0.1/arm-a/v0.2 already complete)
    ("sb-r2egym-new24", "w4a", True, True),
    ("sb-ota-r2egym-30", "w4a", True, True),
    ("sb-57t-mixed-rlvr", "w4a", True, True),
    ("sb-0921-dr-doom", "w4a", False, True),
    ("sb-antidoom-s12", "w4b", False, True),
    ("sb-antidoom-kl20", "w4b", False, True),
    ("sb-bfcl-recovery", "w4b", False, True),
    ("sb-bfcl-ftpo", "w4b", False, True),
    ("sb-merge-nupa-100", "w4c", False, True),
    ("sb-merge-c2-ties", "w4c", False, True),
    ("sb-merge-c3-lin", "w4c", False, True),
    ("sb-merge-c4-ad05", "w4c", False, True),
    ("sb-smartie-49-s12", "w4d", False, True),
    ("sb-smartie-57-s8", "w4d", False, True),
    ("sb-id-a13", "w4d", False, True),
    ("sb-v0.25", "w4d", True, True),
    # Wave 4e: 5 December full-23 Snowballs (need uniform A3 k=0,50 + C10_native; GPQA-D already complete)
    ("sb-dk-0921", "w4e", False, True),
    ("sb-dk-1005", "w4e", False, True),
    ("sb-v0.1", "w4e", False, True),
    ("sb-arm-a", "w4e", False, True),
    ("sb-v0.2", "w4e", False, True),
]


def register_watchdog(entries: list[dict]) -> None:
    if not entries:
        return
    lock_path = WATCHDOG_REGISTRY.with_suffix(".lock")
    with open(lock_path, "a+") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            data = yaml.safe_load(WATCHDOG_REGISTRY.read_text()) or {}
            existing = data.setdefault("entries", [])
            ids = {e.get("id") for e in existing if isinstance(e, dict)}
            added = 0
            for e in entries:
                if e["id"] not in ids:
                    existing.append(e)
                    ids.add(e["id"])
                    added += 1
            if added:
                WATCHDOG_REGISTRY.write_text(yaml.safe_dump(data, sort_keys=False))
                print(f"Registered {added} watchdog entries in {WATCHDOG_REGISTRY}")
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)
    subprocess.run([str(WATCHDOG_VALIDATOR)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Submit COORD-0755 Snowball cohort waves.")
    ap.add_argument("--waves", nargs="+", required=True, help="Wave names (e.g. w1a w1b) or 'all'")
    ap.add_argument("--cluster", required=True, choices=("cw-rno2a", "cw-us-west-01a", "cw-us-east-02a"))
    ap.add_argument("--models", nargs="*", default=None, help="Optional subset of short_ids")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--priority", choices=("batch",), default="batch")
    ap.add_argument("--user", default=os.environ.get("USER", "<user>"))
    ap.add_argument("--owner-session", default=os.environ.get("RHIZOME_SESSION", "<session>"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    want_waves = set(args.waves)
    selected = [t for t in WAVE_PLAN if "all" in want_waves or t[1] in want_waves]
    if args.models:
        want_m = set(args.models)
        selected = [t for t in selected if t[0] in want_m]

    manifest_s3 = f"s3://marin-us-east-02a/users/{args.user}/amb193/snowball_cohort/cohort_manifest_verified.json"
    scores_root_s3 = f"s3://marin-us-east-02a/users/{args.user}/amb193/snowball_cohort/scores"
    meta = cluster_meta(args.user)[args.cluster]
    new_watchdog: list[dict] = []
    for short_id, wave, run_gpqa, run_a3 in selected:
        job_name = f"amb193-sb-{short_id.removeprefix('sb-')}{args.suffix}"
        out_path = f"{scores_root_s3}/{short_id}.json"
        scorer_cmd = [
            "python",
            "logbooks/193-agentic-macro-bpb/scripts/score_snowball_cohort.py",
            "--manifest-path", manifest_s3,
            "--short-id", short_id,
            "--target-cluster", args.cluster,
            "--choices-dataset-root", meta["choices_root"],
            "--a3-tasks-path", meta["a3_tasks"],
            "--output-path", out_path,
            "--priority", args.priority,
        ]
        if run_gpqa:
            scorer_cmd.append("--run-gpqa")
        if run_a3:
            scorer_cmd.append("--run-a3")

        iris_cmd = [
            "uv", "run", "iris", "--cluster=marin", "job", "run",
            "--no-wait",
            "--job-name", job_name,
            "--region", meta["region"],
            "--cpu", "4",
            "--memory", "16GB",
            "--enable-extra-resources",
            "--priority", args.priority,
            "--tracking-category", "evaluation",
            "--tracking-gh-issue", "https://github.com/marin-community/marin-logbooks/issues/193",
            "--description", f"#193 COORD-0755 Snowball cohort ({wave}): {short_id}",
            "--secret-behavior", "isolate",
            "--secret-ref", "secret/tasks/users/me/hf",
            "--secret-ref", "secret/tasks/users/me/evals",
            "--egress-allow", "app.daytona.io",
            "--egress-allow", "*.app.daytona.io",
            "--egress-allow", "s3.us-east-1.amazonaws.com:443",
            "--sync-package", "marin-core",
            "--sync-package", "marin-shellbox",
            "--extra", "daytona",
            "--",
            *scorer_cmd,
        ]
        if args.dry_run:
            print(f"[DRY-RUN] {job_name} ({wave}, gpqa={run_gpqa}, a3={run_a3}, cluster={args.cluster})")
            continue
        print(f"Submitting {job_name} ({wave}, gpqa={run_gpqa}, a3={run_a3}, cluster={args.cluster})...")
        subprocess.run(iris_cmd, check=True, cwd=REPO_ROOT)
        new_watchdog.append({
            "id": job_name,
            "owner": args.owner_session,
            "description": f"#193 COORD-0755 Snowball cohort ({wave}): {short_id} on {args.cluster} BATCH",
            "stall_threshold_minutes": 180,
            "iris": {"cluster": "marin", "job": f"/{args.user}/{job_name}"},
            "probe": {"type": "iris_task_states", "cluster": "marin", "job": f"/{args.user}/{job_name}"},
        })

    if not args.dry_run and new_watchdog:
        register_watchdog(new_watchdog)
        print(f"Submitted and watchdog-validated {len(new_watchdog)} jobs.")


if __name__ == "__main__":
    main()
