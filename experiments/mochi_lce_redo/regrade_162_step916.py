# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""COORD-1015: Forensic audit + CPU responses_from regrade of #162 step-916 aa-lcr & imo-answerbench.

Takes over orphaned `/benfeuer/lcemix-eval-step916-judged` on cw-rno2a (`s3://marin-rno2a/marin/evals`):
1. Inspects both failed FineStore archives in-region and prints exact infra_error causes.
2. Publishes the fixed `aa-lcr` (VERSION="2026.12.30") and `imo-answerbench` (VERSION="2026.12.30.1")
   corpora on `s3://marin-rno2a/marin` using PR #13984 SHA `53c194235b9`.
3. Regrades both benchmarks on CPU from their saved model responses (`responses_from`) with zero
   solver calls and writes canonical SUCCEEDED EvalRunRecords under `s3://marin-rno2a/marin/evals`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
from collections import Counter
from contextlib import ExitStack
from datetime import UTC, datetime
from urllib.parse import quote

from evalrecords.eval_stats import Coverage, Measurement, measurement_interval
from evalrecords.records import MetricKind, PromptFormat, RunStatus, read_record, record_path, write_record
from evalrecords.rollout_attempts import RUN_OBJECT
from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts
from finestore.reader import ReadView
from fray.current_client import current_client
from fray.types import ResourceConfig
from iris.client.client import get_iris_ctx
from marin.evaluation.task_worker import execute_with_retries
from marin.execution.step_runner import StepRunner
from marin.rollouts.evaluation import EvaluationRunConfig
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.secrets import require_secret
from taskcompendium.evaluation.corpus import evaluation_protocol
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, SelectionStatus
from verifyit.modes.grade_judge import JudgeConnection
from zephyr.context import ZephyrContext

from experiments.evaluation.curated import corpus_key, corpus_steps, resolve_selection
from experiments.evaluation.evals import evaluation_for
from experiments.post_training.task_curation.campaign import CampaignRuntime

logger = logging.getLogger(__name__)

REGIONAL_PREFIX = "s3://marin-rno2a/marin"
RECORDS_PREFIX = prefix_join(REGIONAL_PREFIX, "evals")
JUDGE_ENDPOINT = "https://api.together.xyz/v1"
FIX_GIT_SHA = "53c194235b9fcafb602c0cd10c9ca4960e5c85a4"
REGRADE_SUFFIX = "regrade-coord1015"
UNUSED_SOLVER_ENDPOINT = "http://127.0.0.1:1/v1"
FILER_BASE = "https://filer.marina.oa.dev/#"

TARGETS: dict[str, dict[str, str]] = {
    "aa-lcr": {
        "old_run_id": "lcemix-r4-snowball-lce-step157916-aa-lcr-80af788e09f3584f81b3aa7f805096e5",
        "expected_version": "2026.12.30",
    },
    "imo-answerbench": {
        "old_run_id": "lcemix-r4-snowball-lce-step157916-imo-answerbench-cfc4fc6b281c52af92f5ab23458cdb9d",
        "expected_version": "2026.12.30.1",
    },
}


def _filer_link(uri: str) -> str:
    return f"{FILER_BASE}{quote(uri, safe='')}"


def inspect_old_archive(results_path: str) -> dict[str, object]:
    """Summarize outcomes and exact infra_error causes from a failed source archive."""
    reader = ReadView(results_path)
    attempts = terminal_attempts(
        reader,
        columns=("dataset", "source_row", "task_id", "trial", "retry", "phase", "outcome", "stop_reason", "error"),
    )
    outcomes: Counter[str] = Counter()
    error_messages: Counter[str] = Counter()
    stop_reasons: Counter[str] = Counter()
    for row in attempts.values():
        outcome = row["outcome"] or "unfinished"
        outcomes[outcome] += 1
        stop_reasons[row["stop_reason"] or "unknown"] += 1
        if outcome not in SCORED_OUTCOMES:
            err = str(row.get("error") or "no_error_text")
            # Collapse long traces to first 180 chars for compact diagnostic grouping.
            error_messages[err.splitlines()[0][:180]] += 1
    return {
        "results_path": results_path,
        "n_terminal_attempts": len(attempts),
        "outcomes": dict(outcomes),
        "stop_reasons": dict(stop_reasons),
        "non_scored_errors": dict(error_messages.most_common(10)),
    }


def publish_corpus(bench: str, expected_version: str, records_prefix: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Publish one bumped benchmark corpus on the regional prefix and verify its exact version."""
    os.environ["MARIN_PREFIX"] = REGIONAL_PREFIX
    protocol = resolve_selection(evaluation_for(bench), PromptFormat.CHAT)
    runtime = CampaignRuntime()
    steps = corpus_steps(protocol, runtime)
    lowered = tuple(step.lower() for step in steps)
    dataset_keys = tuple(corpus_key(step) for step in steps)
    datasets = tuple(spec.output_path for spec in lowered)

    with ExitStack() as stack:
        context = stack.enter_context(
            ZephyrContext(
                client=current_client(),
                max_workers=2,
                resources=ResourceConfig(cpu=2, ram="8g"),
                coordinator_resources=ResourceConfig(cpu=2, ram="8g"),
                chunk_storage_prefix=prefix_join(records_prefix, f"groups/{bench}-{REGRADE_SUFFIX}/chunks"),
                max_concurrent_pipelines=1,
                name=f"regrade162-{bench}-corpus",
            )
        )
        stack.enter_context(runtime.activate(context))
        StepRunner().run(lowered, max_concurrent=1)

    for dpath in datasets:
        prot, manifest = evaluation_protocol(dpath)
        if prot.version != expected_version or manifest.importer_revision != expected_version:
            raise RuntimeError(
                f"Published corpus {dpath} has version={prot.version!r} / "
                f"importer_revision={manifest.importer_revision!r} (expected {expected_version!r})"
            )
    logger.info("Verified published %s corpus version=%s keys=%s", bench, expected_version, dataset_keys)
    return datasets, dataset_keys


def summarize_archive(
    bench: str,
    run_id: str,
    results_path: str,
    expected_source_root: str,
    *,
    max_infra_failure_fraction: float,
) -> dict[str, object]:
    """Verify scored coverage, response reuse, accuracy, 95% CI, length stops, and completion tokens."""
    reader = ReadView(results_path)
    run_blob = reader.read_blob(RUN_OBJECT)
    if run_blob is None:
        raise RuntimeError(f"Regraded archive {results_path} missing {RUN_OBJECT}")
    run_obj = json.loads(run_blob)
    sources = run_obj.get("response_sources") or []
    if not any(src.get("root") == expected_source_root for src in sources):
        raise RuntimeError(
            f"Regraded archive {results_path} missing expected response_source {expected_source_root}: {sources}"
        )

    trials_per_item = int(run_obj["datasets"][0]["protocol"]["trials"]["count"])
    n_selected_rows = sum(
        1
        for sel_row in reader.iter_rows(SELECTIONS_TABLE, columns=("status",))
        if sel_row["status"] == SelectionStatus.SELECTED
    )
    n_attempted = n_selected_rows * trials_per_item

    attempts = terminal_attempts(
        reader,
        columns=(
            "dataset",
            "source_row",
            "task_id",
            "trial",
            "retry",
            "phase",
            "outcome",
            "stop_reason",
            "completion_tokens",
        ),
    )
    n_total = len(attempts)
    outcomes: Counter[str] = Counter()
    stop_reasons: Counter[str] = Counter()
    completion_tokens: list[int] = []
    trial_to_attempt: dict[tuple[str, str], dict] = {}
    for row in attempts.values():
        outcome = row["outcome"] or "unfinished"
        outcomes[outcome] += 1
        if outcome in SCORED_OUTCOMES:
            stop_reasons[row["stop_reason"] or "unknown"] += 1
            ct = row.get("completion_tokens")
            if isinstance(ct, (int, float)) and not isinstance(ct, bool):
                completion_tokens.append(int(ct))
            trial_key = (f"{row['dataset']}/{row['trial']}/{row['retry']}", row["task_id"])
            trial_to_attempt[trial_key] = row

    scores: list[float] = []
    for sample in logical_samples(reader, columns=("trial_id", "doc_id", "metrics", "grading")):
        if (sample["trial_id"], sample["doc_id"]) not in trial_to_attempt:
            continue
        metrics = dict(sample["metrics"] or {})
        score = metrics.get("accuracy")
        if score is None:
            score = (sample["grading"] or {}).get("score")
        if score is not None:
            scores.append(float(score))

    n_scored_outcomes = sum(outcomes.get(o, 0) for o in SCORED_OUTCOMES)
    n_infra_error = outcomes.get("infra_error", 0)
    n_scored = len(scores)
    n_correct = sum(1 for s in scores if s == 1.0)
    accuracy = n_correct / n_scored if n_scored else 0.0
    if (
        n_attempted == 0
        or n_total != n_attempted
        or n_scored_outcomes + n_infra_error != n_attempted
        or n_scored != n_scored_outcomes
        or n_infra_error / n_attempted > max_infra_failure_fraction
    ):
        raise RuntimeError(
            f"Incomplete {bench} regrade at {results_path}: n_attempted={n_attempted}, "
            f"n_total={n_total}, outcomes={dict(outcomes)}, n_scored={n_scored}, "
            f"max_infra_failure_fraction={max_infra_failure_fraction}"
        )

    errors = {k: v for k, v in outcomes.items() if k not in SCORED_OUTCOMES}
    cov = Coverage(
        n_scored=n_scored,
        n_benchmark=n_attempted,
        n_attempted=n_attempted,
        n_correct=n_correct,
        errors=errors,
    )
    meas = Measurement(
        benchmark=bench,
        metric="accuracy",
        kind=MetricKind.BINARY,
        value=accuracy,
        coverage=cov,
        n_correct=n_correct,
        recorded_stderr=None,
        run_id=run_id,
        created_at=datetime.now(UTC).isoformat(),
        status=RunStatus.SUCCEEDED,
        declared=True,
        protocol_metric="accuracy",
        protocol_kind=MetricKind.BINARY,
    )
    ci = measurement_interval(meas)
    len_stops = stop_reasons.get("length", 0)
    return {
        "benchmark": bench,
        "n_attempted": n_attempted,
        "n_scored": n_scored,
        "n_infra_error": n_infra_error,
        "n_correct": n_correct,
        "accuracy": accuracy,
        "ci_low": ci.low,
        "ci_high": ci.high,
        "interval_kind": ci.kind.value,
        "length_stop_count": len_stops,
        "length_stop_fraction": len_stops / n_scored if n_scored else 0.0,
        "mean_completion_tokens": statistics.fmean(completion_tokens) if completion_tokens else None,
        "outcomes": dict(outcomes),
        "stop_reasons": dict(stop_reasons),
        "response_sources": sources,
    }


def regrade_benchmark(
    bench: str,
    old_run_id: str,
    expected_version: str,
    records_prefix: str,
    judge: JudgeConnection,
    *,
    max_attempts: int,
    max_infra_failure_fraction: float,
    force: bool,
) -> dict[str, object]:
    """Audit failed source archive, regrade from saved responses on CPU, and publish SUCCEEDED record."""
    old_rpath = record_path(records_prefix, old_run_id)
    old_record = read_record(old_rpath)
    forensics = inspect_old_archive(old_record.results_path)
    logger.info("Forensics for %s (%s): %s", bench, old_run_id, json.dumps(forensics))

    datasets, dataset_keys = publish_corpus(bench, expected_version, records_prefix)

    new_run_id = f"{old_run_id}-{REGRADE_SUFFIX}"
    new_rpath = record_path(records_prefix, new_run_id)
    new_results_path = prefix_join(prefix_join(records_prefix, new_run_id), "results")

    if not force and StoragePath(new_rpath).exists():
        existing = read_record(new_rpath)
        if existing.status == RunStatus.SUCCEEDED:
            stats = summarize_archive(
                bench,
                new_run_id,
                existing.results_path,
                old_record.results_path,
                max_infra_failure_fraction=max_infra_failure_fraction,
            )
            return {
                "old_run_id": old_run_id,
                "new_run_id": new_run_id,
                "record_path": new_rpath,
                "filer_link": _filer_link(new_rpath),
                "results_path": existing.results_path,
                "forensics": forensics,
                **stats,
            }

    old_reader = ReadView(old_record.results_path)
    old_run_blob = old_reader.read_blob(RUN_OBJECT)
    if old_run_blob is None:
        raise RuntimeError(f"Old archive {old_record.results_path} missing {RUN_OBJECT}")
    old_run = json.loads(old_run_blob)
    run_config = EvaluationRunConfig.model_validate(old_run["config"])

    logger.info(
        "Regrading %s: %s -> %s (responses_from=%s, max_attempts=%d, max_infra=%.4f)",
        bench,
        old_run_id,
        new_run_id,
        old_record.results_path,
        max_attempts,
        max_infra_failure_fraction,
    )
    execute_with_retries(
        datasets=datasets,
        output=new_results_path,
        config=run_config,
        endpoint=UNUSED_SOLVER_ENDPOINT,
        api_key="unused-regrade-only",
        judge_connection=judge,
        max_attempts=max_attempts,
        responses_from=old_record.results_path,
        max_infra_failure_fraction=max_infra_failure_fraction,
    )

    stats = summarize_archive(
        bench,
        new_run_id,
        new_results_path,
        old_record.results_path,
        max_infra_failure_fraction=max_infra_failure_fraction,
    )

    ctx = get_iris_ctx()
    jobs = dict(old_record.jobs)
    if ctx is not None:
        jobs["regrade"] = str(ctx.job_id)

    curated = old_record.evaluation.curated
    if curated is None:
        raise RuntimeError(f"Expected curated eval ref on {old_rpath}")
    updated_eval = old_record.evaluation.model_copy(
        update={"curated": curated.model_copy(update={"datasets": dataset_keys})}
    )
    new_record = old_record.model_copy(
        update={
            "run_id": new_run_id,
            "created_at": datetime.now(UTC).isoformat(),
            "status": RunStatus.SUCCEEDED,
            "error": None,
            "results_path": new_results_path,
            "evaluation": updated_eval,
            "provenance": old_record.provenance.model_copy(update={"git_sha": FIX_GIT_SHA, "git_dirty": False}),
            "jobs": jobs,
            "log_tails": {},
        }
    )
    written = write_record(new_record, records_prefix)
    logger.info(
        "Wrote SUCCEEDED regraded record %s (%s: acc=%.4f [%d/%d], ci=[%.4f, %.4f])",
        written,
        bench,
        stats["accuracy"],
        stats["n_correct"],
        stats["n_scored"],
        stats["ci_low"],
        stats["ci_high"],
    )
    return {
        "old_run_id": old_run_id,
        "new_run_id": new_run_id,
        "record_path": written,
        "filer_link": _filer_link(written),
        "results_path": new_results_path,
        "forensics": forensics,
        **stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-prefix", default=RECORDS_PREFIX)
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=tuple(TARGETS),
        default=[],
        help="Benchmark(s) to regrade (defaults to aa-lcr and imo-answerbench)",
    )
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--max-infra-failure-fraction", type=float, default=0.02)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    configure_coreweave_s3()
    judge = JudgeConnection(JUDGE_ENDPOINT, require_secret("TOGETHER_API_KEY"))

    benchmarks = tuple(args.benchmark) if args.benchmark else tuple(TARGETS)
    summary = [
        regrade_benchmark(
            bench,
            TARGETS[bench]["old_run_id"],
            TARGETS[bench]["expected_version"],
            args.records_prefix,
            judge,
            max_attempts=args.max_attempts,
            max_infra_failure_fraction=args.max_infra_failure_fraction,
            force=args.force,
        )
        for bench in benchmarks
    ]
    print("COORD1015_REGRADE_SUMMARY_JSON=" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
