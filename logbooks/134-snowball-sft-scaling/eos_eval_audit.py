# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize corrected eval artifacts in Reno without returning prompts or completions."""

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from format_audit import read_optional
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.task_errors import AGENT_TIMEOUT_ERROR, CONTEXT_LENGTH_EXCEEDED_ERROR

ROOT = StoragePath("s3://marin-rno2a/marin/experiments/sftscale134")
DOSES = (1000, 3162, 10000, 31623, 94334)
ASSIGNED = {"swe100": 300, "tb2": 6, "bfcl": 369, "aime": 180}
ARMS = ("base", "pooled", "deepswe", "pooled-n3162", "deepswe-n3162", "pooled-n10000", "deepswe-nmax")
SAMPLE_TRIALS = 8


def read_json(path: StoragePath) -> dict:
    return json.loads(path.read_bytes())


def provider_summary(calls: list[tuple]) -> dict:
    finishes = Counter(str(reason) for reason, _, _ in calls)
    stops = Counter(str(stop) for _, stop, _ in calls)
    tokens = [count for _, _, count in calls if isinstance(count, int)]
    return {
        "provider_responses": len(calls),
        "finish": finishes,
        "stop": stops,
        "length_at_16384": sum(reason == "length" and count == 16384 for reason, _, count in calls),
        "length_token_counts": Counter(str(count) for reason, _, count in calls if reason == "length"),
        "max_tokens": max(tokens, default=None),
    }


def harbor_sample(path: StoragePath, trial: dict) -> tuple[list[tuple], int]:
    trial_uri = trial.get("trial_uri") or ""
    folder = StoragePath(trial_uri) if trial_uri.startswith(f"{path.parent}/") else path.parent
    log = read_optional(folder / "trial.log") or ""
    calls = []
    for path in sorted((folder / "agent/episode-*/debug.json").glob(), key=str)[:24]:
        response = read_json(path).get("response") or {}
        for choice in response.get("choices") or []:
            calls.append(
                (
                    choice.get("finish_reason"),
                    choice.get("stop_reason"),
                    (response.get("usage") or {}).get("completion_tokens"),
                )
            )
    return calls, log.count("Output length exceeded:")


def summarize_harbor(trials: list[tuple[StoragePath, dict]], base: list[dict]) -> dict:
    finished = [(path, trial) for path, trial in trials if trial.get("finished_at")]
    errors = Counter(
        (trial.get("exception_info") or {}).get("exception_type") or "unnamed"
        for _, trial in finished
        if trial.get("exception_info")
    )
    tasks = set()
    scored = []
    for _, trial in finished:
        error = (trial.get("exception_info") or {}).get("exception_type")
        verdict = ((trial.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        if error in (AGENT_TIMEOUT_ERROR, CONTEXT_LENGTH_EXCEEDED_ERROR):
            verdict = verdict if verdict is not None else 0
        elif trial.get("exception_info") or verdict is None:
            continue
        tasks.add(Path(trial["config"]["task"]["path"]).name)
        scored.append(verdict)
    baseline = [row["score"] for row in base if row["task_id"] in tasks and row["score"] is not None]
    provider = []
    length_logs = 0
    sampled = sorted(finished, key=lambda row: str(row[0]))[:SAMPLE_TRIALS]
    for path, trial in sampled:
        responses, length_count = harbor_sample(path, trial)
        provider.extend(responses)
        length_logs += length_count
    return {
        "finished": len(finished),
        "scored": len(scored),
        "passes": sum(value == 1 for value in scored),
        "errors": errors,
        "matched_base_scored": len(baseline),
        "matched_base_passes": sum(value == 1 for value in baseline),
        "sampled_trials": len(sampled),
        "sampled_length_log_events": length_logs,
        "provider": provider_summary(provider),
    }


def phase1(pool: ThreadPoolExecutor, base: list[dict]) -> dict:
    result = {}
    for dose in DOSES:
        reports = {}
        for benchmark, assigned in ASSIGNED.items():
            path = ROOT / f"evals-eos-v1/sftscale134-n{dose}-eos-v1-{benchmark}-*/results/harbor_jobs/*/*/result.json"
            paths = sorted(path.glob(), key=str)
            rows = list(zip(paths, pool.map(read_json, paths), strict=True))
            base_rows = [row for row in base if row["benchmark"] == benchmark]
            report = summarize_harbor(rows, base_rows)
            report["assigned"] = assigned
            reports[benchmark] = report
        result[str(dose)] = reports
        print(json.dumps({"phase1": dose, "summary": reports}), flush=True)
    return result


def phase3(pool: ThreadPoolExecutor) -> dict:
    output = {}
    for benchmark in ("imo", "healthbench"):
        for arm in ARMS:
            records = "evals-v1" if arm == "base" else "evals-eos-v1"
            path = ROOT / f"phase3-v1/{records}/{benchmark}/{arm}/trials/*.json"
            rows = list(pool.map(read_json, path.glob()))
            by_suite: dict[str, Counter] = {}
            calls = []
            for row in rows:
                suite = row.get("suite", benchmark)
                counts = by_suite.setdefault(suite, Counter())
                counts["finished"] += 1
                counts["scored"] += row.get("score") is not None
                counts["passes"] += row.get("score") == 1
                if error := row.get("error"):
                    counts[error] += 1
                turns = [row.get("phase1") or {}]
                turns.extend(turn for attempt in row.get("finishing", []) for turn in attempt.get("turns", []))
                for turn in turns:
                    if "native_finish_reason" in turn:
                        calls.append((turn["native_finish_reason"], turn.get("stop_reason"), turn.get("native_tokens")))
                if "finish_reason" in row:
                    calls.append((row["finish_reason"], row.get("stop_reason"), row.get("completion_tokens")))
            key = f"{benchmark}/{arm}"
            output[key] = {"result_files": len(rows), "suites": by_suite, "provider": provider_summary(calls)}
            print(json.dumps({"phase3": key, **output[key]}), flush=True)
    return output


def audit() -> None:
    base = read_json(ROOT / "evals/seals-v1/n0.json")["trials"]
    observed = datetime.now(UTC)
    with ThreadPoolExecutor(max_workers=12) as pool:
        report = {"observed_at": observed.isoformat(), "phase1": phase1(pool, base), "phase3": phase3(pool)}
    path = ROOT / f"eos-live-audit-v1/{observed:%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"audit": str(path)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=datetime.fromisoformat)
    args = parser.parse_args()
    configure_coreweave_s3()
    while True:
        audit()
        remaining = (args.until - datetime.now(UTC)).total_seconds() if args.until else -math.inf
        if remaining <= 0:
            break
        time.sleep(min(240, remaining))
