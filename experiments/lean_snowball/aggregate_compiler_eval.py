# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate sharded FineStore compiler-eval archives into benchmark metrics, CIs, and failure breakdowns."""

import argparse
import json
import random
from collections import Counter, defaultdict

from finestore.layout import HEAD_FILE
from finestore.store import DataStore
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

DEFAULT_RECORDS_PREFIX = "s3://marin-rno2a/marin/experiments/lean-snowball/evals"


def _bootstrap_ci(per_problem_means: list[float], *, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not per_problem_means:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(per_problem_means)
    samples: list[float] = []
    for _ in range(n_boot):
        s = sum(per_problem_means[rng.randrange(n)] for _ in range(n)) / n
        samples.append(s)
    samples.sort()
    return (samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot)])


def _is_passed(grading: dict) -> bool:
    if grading.get("passed") is True:
        return True
    score = grading.get("score")
    return score is not None and float(score) >= 1.0


def _classify_failure(grading: dict, stop_reason: str | None) -> str:
    if _is_passed(grading):
        return "passed"
    detail_raw = grading.get("detail")
    detail: dict = {}
    if isinstance(detail_raw, str):
        try:
            detail = json.loads(detail_raw)
        except json.JSONDecodeError:
            detail = {"raw": detail_raw}
    elif isinstance(detail_raw, dict):
        detail = detail_raw
    status = detail.get("status")
    err = str(detail.get("error") or "")
    diag = detail.get("diagnostics") or {}
    stderr_text = str(diag.get("stderr") or "")
    verdict_status = ""
    verdict_reason = ""
    for line in reversed(stderr_text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                verdict_status = str(parsed.get("status") or "").lower()
                verdict = parsed.get("verdict") or {}
                verdict_reason = str(verdict.get("error") or "")
                targets = verdict.get("targets") or []
                if targets and isinstance(targets[0], dict):
                    verdict_reason = f"{verdict_reason} {targets[0].get('reason') or ''}".strip()
                break
            except json.JSONDecodeError:
                pass
    reason = f"{detail.get('detail') or ''} {err} {verdict_status} {verdict_reason}".lower()
    if status == "unavailable":
        return "infra_error"
    if "timeout" in reason or stop_reason == "timeout":
        return "timeout"
    if "sorryax" in reason or "sorry" in reason or "disallowed axiom" in reason or "native_decide" in reason:
        return "sorry_or_axiom"
    if (
        "statement" in reason
        or "header" in reason
        or "prefix" in reason
        or "target" in reason
        or "declaration" in reason
        or "type mismatch" in reason
    ):
        return "wrong_statement"
    if "compile" in reason or "build_failed" in reason or "candidate" in verdict_status or "error" in reason:
        return "did_not_compile"
    if stop_reason in ("length", "max_turns"):
        return f"stop_{stop_reason}"
    return "other_fail"


def _discover_archives(prefix: str, run_id: str) -> list[str]:
    pattern = StoragePath(f"{prefix.rstrip('/')}/{run_id}-*/results/{HEAD_FILE}")
    archives = [str(StoragePath(p).parent) for p in pattern.glob()]
    return sorted(archives)


def aggregate(prefix: str, run_id: str, output_path: str | None) -> dict:
    archives = _discover_archives(prefix, run_id)
    if not archives:
        raise ValueError(f"No FineStore archives found under {prefix} for run_id={run_id}")

    by_task: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for uri in archives:
        store = DataStore.open(uri)
        view = store.read_view()
        if "samples" not in view.table_names():
            continue
        for row in view.iter_rows("samples"):
            task = str(row.get("task") or "unknown")
            doc_id = str(row.get("doc_id") or "")
            by_task[task][doc_id].append(row)

    summary: dict[str, dict] = {}
    for task, docs in sorted(by_task.items()):
        per_prob_pass1: list[float] = []
        per_prob_passk: list[float] = []
        failure_counts: Counter[str] = Counter()
        total_attempts = 0
        passed_attempts = 0
        sample_failures: list[dict] = []

        for doc_id, rows in sorted(docs.items()):
            # Deduplicate by trial_id if needed
            seen: dict[str, dict] = {}
            for r in rows:
                tid = str(r.get("trial_id") or len(seen))
                seen[tid] = r
            deduped = list(seen.values())
            passes = 0
            for r in deduped:
                total_attempts += 1
                grading = r.get("grading") or {}
                if isinstance(grading, str):
                    grading = json.loads(grading)
                passed = _is_passed(grading)
                if passed:
                    passes += 1
                    passed_attempts += 1
                cat = _classify_failure(grading, r.get("stop_reason"))
                failure_counts[cat] += 1
                if not passed and len(sample_failures) < 20:
                    sample_failures.append(
                        {
                            "doc_id": doc_id,
                            "trial_id": r.get("trial_id"),
                            "category": cat,
                            "grading": grading,
                            "output_tail": str(r.get("output") or "")[-600:],
                        }
                    )
            per_prob_pass1.append(passes / len(deduped))
            per_prob_passk.append(1.0 if passes > 0 else 0.0)

        n_probs = len(docs)
        avg_pass1 = sum(per_prob_pass1) / n_probs if n_probs else 0.0
        passk = sum(per_prob_passk) / n_probs if n_probs else 0.0
        ci_low, ci_high = _bootstrap_ci(per_prob_pass1)
        passk_low, passk_high = _bootstrap_ci(per_prob_passk)
        summary[task] = {
            "problems": n_probs,
            "attempts": total_attempts,
            "passed_attempts": passed_attempts,
            "proved_any_attempt": int(sum(per_prob_passk)),
            "avg8_pass1": round(avg_pass1, 4),
            "avg8_pass1_ci95": [round(ci_low, 4), round(ci_high, 4)],
            "pass8": round(passk, 4),
            "pass8_ci95": [round(passk_low, 4), round(passk_high, 4)],
            "failure_breakdown": dict(failure_counts),
            "sample_failures": sample_failures,
        }

    result = {"run_id": run_id, "archives": len(archives), "benchmarks": summary}
    if output_path:
        StoragePath(output_path).write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk != "sample_failures"} for k, v in summary.items()}, indent=2
        )
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--records-prefix", default=DEFAULT_RECORDS_PREFIX)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    configure_coreweave_s3()
    aggregate(args.records_prefix, args.run_id, args.output)


if __name__ == "__main__":
    main()
