# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regrade saved IMO-AnswerBench model responses across #202 eval arms (COORD-0715).

Publishes the bumped IMO-AnswerBench corpus (VERSION="2026.12.30", identical to main's
imobench.py spec except GLM-5.3-Flash judge budget: max_completion_tokens=32768,
incomplete_retry_tokens=65536, completion_policy=COMPLETED_TEXT, strip_reasoning_blocks=True,
request_timeout=600, transport_budget=1200) once on cw-us-east-08a, then regrades each
requested arm's stored 1,596/1,596 model responses using ``responses_from`` with zero solver
GPU/HTTP calls and writes canonical SUCCEEDED EvalRunRecords under
s3://marin-us-east-08a/marin/evals.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from contextlib import ExitStack
from datetime import UTC, datetime

from evalrecords.records import (
    PromptFormat,
    RunStatus,
    read_record,
    record_path,
    write_record,
)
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
from rigging.provenance import git_output
from rigging.secrets import require_secret
from taskcompendium.evaluation.corpus import evaluation_protocol
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, SelectionStatus
from verifyit.modes.grade_judge import JudgeConnection
from zephyr.context import ZephyrContext

from experiments.evaluation.curated import corpus_key, corpus_steps, resolve_selection
from experiments.evaluation.evals import evaluation_for
from experiments.post_training.task_curation.campaign import CampaignRuntime

logger = logging.getLogger(__name__)

REGIONAL_PREFIX = "s3://marin-us-east-08a/marin"
RECORDS_PREFIX = prefix_join(REGIONAL_PREFIX, "evals")
JUDGE_ENDPOINT = "https://api.together.xyz/v1"
EXPECTED_VERSION = "2026.12.30"
REGRADE_SUFFIX = "regrade-imo-32k65k"
UNUSED_SOLVER_ENDPOINT = "http://127.0.0.1:1/v1"

ARM_OLD_RUN_IDS: dict[str, str] = {
    "pre_lce": "mochilce-mochi-base-step390251-merged-eotfix-imo-answerbench-75a30cd2c29d5fc5a56de9f605b3fc19",
    "post_lce": "mochilce-mochi-base-step393491-eotfix-imo-answerbench-176a094493bd5604820b6a4d47dc123c",
    "pre_lce_h3orth": "mochilce-mochi-hook-202-pre390k-h3orth-imo-answerbench-4c04f232f84156b4930b32e024274cb1",
    "post_lce_h3orth": "mochilce-mochi-hook-202-post393k-h3orth-imo-answerbench-1219bad9b65655faaca6921b39aa92f7",
}


def publish_imo_corpus(records_prefix: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Publish the bumped IMO-AnswerBench corpus once on the regional prefix."""
    os.environ.setdefault("MARIN_PREFIX", REGIONAL_PREFIX)
    protocol = resolve_selection(evaluation_for("imo-answerbench"), PromptFormat.CHAT)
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
                chunk_storage_prefix=prefix_join(records_prefix, f"groups/imo-answerbench-{REGRADE_SUFFIX}/chunks"),
                max_concurrent_pipelines=1,
                name="imo-answerbench-regrade-corpus",
            )
        )
        stack.enter_context(runtime.activate(context))
        StepRunner().run(lowered, max_concurrent=1)

    logger.info("Published fixed IMO-AnswerBench corpus: keys=%s paths=%s", dataset_keys, datasets)
    for dpath in datasets:
        prot, manifest = evaluation_protocol(dpath)
        if prot.version != EXPECTED_VERSION or manifest.importer_revision != EXPECTED_VERSION:
            raise RuntimeError(
                f"Published corpus {dpath} has unexpected version={prot.version!r} / "
                f"importer_revision={manifest.importer_revision!r} (expected {EXPECTED_VERSION!r})"
            )
    logger.info("Verified published IMO-AnswerBench corpus version=%s", EXPECTED_VERSION)
    return datasets, dataset_keys


def summarize_regraded_archive(results_path: str, expected_source_root: str) -> dict[str, object]:
    """Verify 100% scored coverage (graded + submission_failure, zero infra_error) and response reuse."""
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
    outcomes: dict[str, int] = {}
    stop_reasons: dict[str, int] = {}
    trial_to_attempt: dict[tuple[str, str], dict] = {}
    for row in attempts.values():
        outcome = row["outcome"] or "unfinished"
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        sr = row["stop_reason"] or "unknown"
        stop_reasons[sr] = stop_reasons.get(sr, 0) + 1
        if outcome in SCORED_OUTCOMES:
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
    n_scored = len(scores)
    n_correct = sum(1 for s in scores if s == 1.0)
    accuracy = n_correct / n_scored if n_scored else 0.0
    if (
        n_attempted == 0
        or n_total != n_attempted
        or n_scored_outcomes != n_attempted
        or n_scored != n_attempted
        or outcomes.get("infra_error", 0) != 0
    ):
        raise RuntimeError(
            f"Incomplete IMO-AnswerBench regrade at {results_path}: n_attempted={n_attempted}, "
            f"n_total={n_total}, outcomes={outcomes}, n_scored={n_scored}"
        )
    return {
        "n_attempted": n_attempted,
        "n_total": n_total,
        "n_scored": n_scored,
        "n_correct": n_correct,
        "accuracy": accuracy,
        "outcomes": outcomes,
        "stop_reasons": stop_reasons,
        "response_sources": sources,
    }


def regrade_one(
    old_run_id: str,
    datasets: tuple[str, ...],
    dataset_keys: tuple[str, ...],
    records_prefix: str,
    judge: JudgeConnection,
    *,
    force: bool = False,
) -> dict[str, object]:
    """Regrade a single arm's saved IMO-AnswerBench responses and publish its SUCCEEDED record."""
    old_rpath = record_path(records_prefix, old_run_id)
    old_record = read_record(old_rpath)
    new_run_id = f"{old_run_id}-{REGRADE_SUFFIX}"
    new_rpath = record_path(records_prefix, new_run_id)
    new_results_path = prefix_join(prefix_join(records_prefix, new_run_id), "results")

    if not force and StoragePath(new_rpath).exists():
        existing = read_record(new_rpath)
        if existing.status == RunStatus.SUCCEEDED:
            stats = summarize_regraded_archive(existing.results_path, old_record.results_path)
            logger.info("Already completed %s: %s", new_run_id, stats)
            return {
                "old_run_id": old_run_id,
                "new_run_id": new_run_id,
                "record_path": new_rpath,
                "results_path": existing.results_path,
                **stats,
            }

    old_reader = ReadView(old_record.results_path)
    old_run_blob = old_reader.read_blob(RUN_OBJECT)
    if old_run_blob is None:
        raise RuntimeError(f"Old archive {old_record.results_path} missing {RUN_OBJECT}")
    old_run = json.loads(old_run_blob)
    run_config = EvaluationRunConfig.model_validate(old_run["config"])

    logger.info(
        "Regrading %s -> %s (responses_from=%s)",
        old_run_id,
        new_run_id,
        old_record.results_path,
    )
    execute_with_retries(
        datasets=datasets,
        output=new_results_path,
        config=run_config,
        endpoint=UNUSED_SOLVER_ENDPOINT,
        api_key="unused-regrade-only",
        judge_connection=judge,
        max_attempts=5,
        responses_from=old_record.results_path,
        max_infra_failure_fraction=0.0,
    )

    stats = summarize_regraded_archive(new_results_path, old_record.results_path)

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
    git_sha = git_output("rev-parse", "HEAD") or old_record.provenance.git_sha
    new_record = old_record.model_copy(
        update={
            "run_id": new_run_id,
            "created_at": datetime.now(UTC).isoformat(),
            "status": RunStatus.SUCCEEDED,
            "error": None,
            "results_path": new_results_path,
            "evaluation": updated_eval,
            "provenance": old_record.provenance.model_copy(update={"git_sha": git_sha, "git_dirty": False}),
            "jobs": jobs,
            "log_tails": {},
        }
    )
    written = write_record(new_record, records_prefix)
    logger.info(
        "Wrote SUCCEEDED regraded record %s (acc=%.4f, %d/%d)",
        written,
        stats["accuracy"],
        stats["n_correct"],
        stats["n_scored"],
    )
    return {
        "old_run_id": old_run_id,
        "new_run_id": new_run_id,
        "record_path": written,
        "results_path": new_results_path,
        **stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-prefix", default=RECORDS_PREFIX)
    parser.add_argument(
        "--arm",
        action="append",
        choices=tuple(ARM_OLD_RUN_IDS),
        default=[],
        help="Arm(s) to regrade (defaults to all 4 arms)",
    )
    parser.add_argument("--force", action="store_true", help="Re-run even if SUCCEEDED regraded record already exists")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    configure_coreweave_s3()
    judge = JudgeConnection(JUDGE_ENDPOINT, require_secret("TOGETHER_API_KEY"))
    datasets, dataset_keys = publish_imo_corpus(args.records_prefix)

    arms = tuple(args.arm) if args.arm else tuple(ARM_OLD_RUN_IDS)
    summary: list[dict[str, object]] = []
    for arm in arms:
        summary.append(
            regrade_one(
                ARM_OLD_RUN_IDS[arm],
                datasets,
                dataset_keys,
                args.records_prefix,
                judge,
                force=args.force,
            )
        )

    print("IMO_REGRADE_SUMMARY_JSON=" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
