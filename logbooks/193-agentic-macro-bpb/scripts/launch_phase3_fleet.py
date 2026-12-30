# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit Phase 3 unified scoring jobs (Paloma + Uncheatable + C10_plain) and register watchdog entries (#193)."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEC_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/december_scores.json"
OUTSIDE_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase2_outside_models.json"
PREREG_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase3_preregistration.json"

CLUSTER_BUCKETS = {
    "cw-rno2a": "s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb",
    "cw-us-east-08a": "s3://marin-us-east-08a/marin/users/benfeuer/agentic-macro-bpb",
    "cw-us-west-01a": "s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb",
    "cw-us-east-02a": "s3://marin-us-east-02a/marin/users/benfeuer/agentic-macro-bpb",
}

# Explicit YAML overrides (e.g. Inkling native GB200 instead of H100).
YAML_OVERRIDES = {
    "inkling-2-small": "experiments/evaluation/serve/models/thinkingmachines/Inkling-2-Small.yaml",
}

# Smart cluster placement avoiding saturated cw-us-east-02a.
CLUSTER_OVERRIDES = {
    # December external
    "inkling-2-small": "cw-us-east-08a",
    "glm-5.3-flash": "cw-us-east-08a",
    "mistral-large-4-1t-a52b": "cw-us-east-08a",
    "beam-1.0-501b-a23b-nvfp4": "cw-us-east-08a",
    "k2-horizon-375b-a23b": "cw-us-east-08a",
    "command-a-plus-05-2026-bf16": "cw-us-east-08a",
    "trinity-large-thinking": "cw-us-east-08a",
    "muse-glimmer-30b": "cw-us-west-01a",
    "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16": "cw-us-west-01a",
    "nvidia-nemotron-3-super-120b-a12b-bf16": "cw-us-west-01a",
    "qwen3.8-27b": "cw-us-west-01a",
    "gemma-4-31b-it": "cw-us-west-01a",
    "granite-4.2-30b": "cw-us-west-01a",
    # Base models
    "marin-snowball-base": "cw-rno2a",
    "marin-mochi-base": "cw-us-east-08a",
    "base-trinity-large": "cw-us-east-08a",
    "base-nemotron-3.5-super-vl-120b": "cw-us-west-01a",
    "base-nemotron-3-super-120b": "cw-us-west-01a",
    "base-gemma-4-31b": "cw-us-west-01a",
    "base-nemotron-3.5-lightning-30b": "cw-us-west-01a",
    "base-nemotron-3-nano-30b": "cw-us-west-01a",
    "base-gemma-4-26b-a4b": "cw-us-west-01a",
    "base-qwen3-30b-a3b": "cw-us-west-01a",
    "base-kimi-linear-48b": "cw-us-west-01a",
    "base-trinity-mini": "cw-us-west-01a",
    "base-ling-lite-1.5": "cw-us-west-01a",
    # October external
    "oct-nemotron-3.5-lightning-30b": "cw-us-west-01a",
    "oct-nemotron-3-nano-30b": "cw-us-west-01a",
    "oct-gemma-4-26b-a4b": "cw-us-west-01a",
    "oct-qwen3-coder-30b": "cw-us-west-01a",
    "oct-kimi-linear-48b": "cw-us-west-01a",
    "oct-trinity-mini": "cw-us-west-01a",
    "oct-ling-lite-1.5": "cw-us-west-01a",
    "oct-kolibri-1": "cw-us-west-01a",
    "oct-k2-horizon-mova-36b": "cw-us-west-01a",
    "oct-qwen3-next-80b": "cw-us-west-01a",
    "oct-qwen3.6-35b-a3b": "cw-us-west-01a",
    "oct-gpt-oss-20b": "cw-us-west-01a",
    "oct-glm-4.7-flash": "cw-us-west-01a",
}


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:48]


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


def build_jobs(wave: str, suffix: str) -> list[dict]:
    dec = json.loads(DEC_JSON.read_text())
    out = json.loads(OUTSIDE_JSON.read_text())
    prereg = json.loads(PREREG_JSON.read_text())

    jobs: list[dict] = []
    if wave in ("marin_full23", "marin_all", "all"):
        for c in dec["checkpoints"]:
            if wave == "marin_full23" and not c.get("complete_23"):
                continue
            cid = c["id"]
            cluster = c["cluster"]
            jobs.append(
                {
                    "model_id": cid,
                    "kind": "checkpoint",
                    "cluster": cluster,
                    "priority": "interactive",
                    "job_name": f"amb193-p3-{slugify(cid)}{suffix}",
                    "args": ["--checkpoint-id", cid],
                }
            )
    if wave in ("marin_merges",):
        for c in dec["checkpoints"]:
            if c.get("complete_23"):
                continue
            cid = c["id"]
            jobs.append(
                {
                    "model_id": cid,
                    "kind": "checkpoint",
                    "cluster": c["cluster"],
                    "priority": "interactive",
                    "job_name": f"amb193-p3-{slugify(cid)}{suffix}",
                    "args": ["--checkpoint-id", cid],
                }
            )
    if wave in ("dec_ext", "all"):
        for m in out["models"]:
            if "december_baseline" not in m["cohorts"] and "december_matrix_extra" not in m["cohorts"]:
                continue
            if not m.get("december_scores"):
                continue
            mid = m["id"]
            cluster = CLUSTER_OVERRIDES.get(mid, m["cluster"])
            yp = YAML_OVERRIDES.get(mid, m["yaml_path"])
            extra = ["--model-yaml", yp, "--model-name", mid]
            if m.get("vllm_release_path"):
                extra += ["--vllm-release-path", m["vllm_release_path"]]
            jobs.append(
                {
                    "model_id": mid,
                    "kind": "external",
                    "cluster": cluster,
                    "priority": "interactive",
                    "job_name": f"amb193-p3-{slugify(mid)}{suffix}",
                    "args": extra,
                }
            )
    if wave in ("base_all", "base_dec", "base_oct", "all"):
        for p in prereg["base_to_post_pairs"]:
            if wave == "base_dec" and "december" not in p["policy_cohorts"]:
                continue
            if wave == "base_oct" and "october" not in p["policy_cohorts"]:
                continue
            bid = p["base_id"]
            cluster = CLUSTER_OVERRIDES[bid]
            jobs.append(
                {
                    "model_id": bid,
                    "kind": "base",
                    "cluster": cluster,
                    "priority": "interactive",
                    "job_name": f"amb193-p3-{slugify(bid)}{suffix}",
                    "args": ["--base-id", bid],
                }
            )
    if wave in ("oct_pairs", "oct_ext", "all"):
        pair_posts = {p["post_id_primary"] for p in prereg["base_to_post_pairs"]}
        for m in out["models"]:
            if "october_baseline" not in m["cohorts"]:
                continue
            mid = m["id"]
            if wave == "oct_pairs" and mid not in pair_posts:
                continue
            cluster = CLUSTER_OVERRIDES.get(mid, m["cluster"])
            yp = YAML_OVERRIDES.get(mid, m["yaml_path"])
            extra = ["--model-yaml", yp, "--model-name", mid]
            if m.get("vllm_release_path"):
                extra += ["--vllm-release-path", m["vllm_release_path"]]
            jobs.append(
                {
                    "model_id": mid,
                    "kind": "external",
                    "cluster": cluster,
                    "priority": "interactive",
                    "job_name": f"amb193-p3-{slugify(mid)}{suffix}",
                    "args": extra,
                }
            )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wave",
        required=True,
        choices=("marin_full23", "marin_merges", "marin_all", "dec_ext", "base_dec", "base_oct", "base_all", "oct_pairs", "oct_ext", "all"),
    )
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model_ids to submit")
    parser.add_argument("--suffix", default="", help="Optional job-name suffix e.g. -v2")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--owner-session", default=None, help="Optional local watchdog owner identifier")
    parser.add_argument("--watchdog-registry", type=Path, default=None, help="Optional local watchdog registry YAML path")
    args = parser.parse_args()

    jobs = build_jobs(args.wave, args.suffix)
    if args.models:
        want = set(args.models)
        jobs = [j for j in jobs if j["model_id"] in want]

    print(f"Prepared {len(jobs)} Phase 3 jobs for wave={args.wave}:")
    wd_entries = []
    for j in jobs:
        cluster = j["cluster"]
        bucket = CLUSTER_BUCKETS[cluster]
        ppl_root = f"{bucket}/v3/perplexity_corpus"
        choices_root = f"{bucket}/v2"
        out_path = f"{bucket}/v3/scores/{j['model_id']}.json"
        cmd = [
            "uv",
            "run",
            "iris",
            "--cluster=marin",
            "job",
            "run",
            "--job-name",
            j["job_name"],
            "--target-cluster",
            cluster,
            "--priority",
            j["priority"],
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
            f"Phase 3 Paloma+Uncheatable+C10_plain for {j['model_id']} (#193)",
            "--secret-behavior",
            "isolate",
            "--secret-ref",
            "secret/tasks/users/me/hf",
            "--no-wait",
            "--",
            "uv",
            "run",
            "python",
            "logbooks/193-agentic-macro-bpb/scripts/score_phase3_all.py",
            *j["args"],
            "--target-cluster",
            cluster,
            "--priority",
            j["priority"],
            "--concurrency",
            str(args.concurrency),
            "--ppl-corpus-root",
            ppl_root,
            "--choices-dataset-root",
            choices_root,
            "--output-path",
            out_path,
        ]
        print(f"  {j['job_name']:52s} cluster={cluster:14s} model={j['model_id']}")
        if not args.dry_run:
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print("    submitted:", res.stdout.strip().splitlines()[-1] if res.stdout.strip() else "ok")
            if args.owner_session and args.watchdog_registry:
                wd_entries.append(
                    {
                        "id": j["job_name"],
                        "owner": args.owner_session,
                        "description": f"#193 Phase 3 Paloma+Uncheatable+C10_plain: {j['model_id']} ({cluster})",
                        "stall_threshold_minutes": 90,
                        "iris": {"cluster": "marin", "job": f"/benfeuer/{j['job_name']}"},
                        "probe": {"type": "iris_task_states", "cluster": "marin", "job": f"/benfeuer/{j['job_name']}"},
                    }
                )

    if wd_entries and not args.dry_run and args.watchdog_registry:
        register_watchdog_entries(wd_entries, args.watchdog_registry)


if __name__ == "__main__":
    main()
