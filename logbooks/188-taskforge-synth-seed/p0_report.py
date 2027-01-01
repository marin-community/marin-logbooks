# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import re
from collections import Counter, defaultdict

from iris.client.client import iris_ctx
from p1_screened_status import effective_slots, screened_cohort_runs, screened_slots
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Timestamp
from rolloutengine.models import GradedRollout
from s3fs.utils import FileExpired
from taskcompendium.models import VerifyitGrader
from taskforge.driver import input_key
from taskforge.effects.events import Resolved, Retrying
from taskforge.effects.issues import LogFailure
from taskforge.effects.log import JsonlSink
from taskforge.model.llm import Completion
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.report import reason_class
from taskforge.resources.rollouts import SolverRollout


def tokens(event):
    if isinstance(event.value, Completion):
        usage = event.value.usage
        return usage.prompt_tokens, usage.completion_tokens
    if isinstance(event.value, GradedRollout):
        usages = [
            step.turn.usage
            for conversation in event.value.rollout.conversations
            for step in conversation.steps
            if step.turn.usage
        ]
        return sum(usage.prompt_tokens for usage in usages), sum(usage.completion_tokens for usage in usages)
    return 0, 0


def sandbox_job_peak(prefix: str) -> dict[str, int]:
    jobs = iris_ctx().client.list_jobs(prefix=prefix)
    changes = Counter()
    observed = preemptions = 0
    now = Timestamp.now()
    for job in jobs:
        if not job.job_id.to_wire().rsplit("/", 1)[-1].startswith("shellbox-") or job.started_at is None:
            continue
        start = job.started_at.epoch_ms()
        end = (job.finished_at or now).epoch_ms()
        if start >= end:
            continue
        changes[start] += 1
        changes[end] -= 1
        observed += 1
        preemptions += job.preemption_count
    running = peak = 0
    for when in sorted(changes):
        running += changes[when]
        peak = max(peak, running)
    return {"sandbox_jobs": observed, "peak_overlapping_sandbox_jobs": peak, "preemptions": preemptions}


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--phase", required=True, choices=("agentic", "chat"))
    parser.add_argument("--runs", required=True)
    parser.add_argument("--stage", choices=("p0", "p1"), default="p0")
    parser.add_argument("--checkpoint", action="store_true", help="Count outcomes without reading transcripts")
    parser.add_argument("--cohort-prefix", help="Read the driver indices for one named wave")
    parser.add_argument("--restart-runs", help="Separate run root for cohorts restarted from fresh history")
    parser.add_argument("--job-prefix", help="Iris job prefix for the combined sandbox lifetime measure")
    args = parser.parse_args()
    root = StoragePath(args.root)
    runs = StoragePath(args.runs)
    restart_runs = StoragePath(args.restart_runs) if args.restart_runs else None
    screened_sources = screened_slots(runs) if args.stage == "p1" else {}
    replacements = effective_slots(runs) if args.stage == "p1" else {}
    cohorts = [
        sample
        for sample in (root / args.stage / "driver-inputs" / args.phase / "*/sample.json").glob()
        if args.cohort_prefix is None or sample.parent.name.startswith(args.cohort_prefix + "-")
    ]
    if args.cohort_prefix and not cohorts:
        parser.error(f"No driver indices found for wave {args.cohort_prefix!r}")
    here = defaultdict(Counter)
    transcripts = []
    incomplete = {}
    rejection_reasons = {}
    task_tokens = {}
    terminal_reasons = defaultdict(Counter)
    receipt = []
    completed = 0
    recorded_metrics = set()
    pool_roots = {runs}
    for sample in cohorts:
        cohort_name = sample.parent.name
        attempts = [runs / cohort_name]
        if restart_runs:
            restarted = restart_runs / cohort_name
            if restarted.exists():
                attempts.append(restarted)
        keys = [input_key(row["proposal"]) for row in json.loads(sample.read_text())["sample"]]
        screened = screened_cohort_runs(runs / cohort_name, keys, screened_sources)
        active = (attempts[-1],) if screened is None else screened
        pool_roots.update(run.parent for run in (*attempts, *(screened or ())))
        completed += bool(active) and all((run / "cohort-metrics.json").exists() for run in active)
        for run in (*attempts, *(screened or ())):
            metrics = run / "cohort-metrics.json"
            if str(metrics) not in recorded_metrics and metrics.exists():
                receipt.append({"cohort": run.name, **json.loads(metrics.read_text())})
                recorded_metrics.add(str(metrics))
        for key in keys:
            family = key.parts[0]
            counts = here[family]
            counts["scheduled"] += 1
            status = next(
                (path for run in reversed(attempts) if (path := run / str(key) / "workpiece.json").exists()),
                None,
            )
            original_status = str(runs / cohort_name / str(key) / "status.json")
            if original_status in replacements:
                replacement = replacements[original_status]
                if not replacement or not (checked := StoragePath(replacement["replacement_status"])).exists():
                    continue
                screened_status = json.loads(checked.read_text())
                status = StoragePath(replacement["replacement_workpiece"])
                if screened_status.get("source_finding"):
                    counts["terminal:held"] += 1
                    terminal_reasons["held"]["screened_source_contract"] += 1
                    continue
            if status is None:
                continue
            try:
                workpiece = WORKPIECE.validate_json(status.read_text())
            except (FileNotFoundError, FileExpired):
                if not args.checkpoint:
                    raise
                counts["checkpoint_read_conflicts"] += 1
                continue
            counts[f"terminal:{workpiece.terminal or 'in_progress'}"] += 1
            if args.stage == "p1" and workpiece.terminal:
                measurement = workpiece.difficulty
                outcome = measurement.band.name if measurement else "UNMEASURED"
                counts[f"difficulty:{outcome}"] += 1
                counts[f"difficulty:{workpiece.terminal}:{outcome}"] += 1
                if measurement:
                    counts[f"pass_rate:{measurement.counterpart_pass_rate:.6g}"] += 1
                if workpiece.terminal in (Terminal.HELD, Terminal.ABANDONED, Terminal.REJECTED):
                    last = workpiece.decisions[-1] if workpiece.decisions else None
                    labels = {reason_class(value) for value in getattr(last, "reasons", ())}
                    reasons = {
                        label if re.fullmatch(r"(?:bug:)?[A-Za-z_][A-Za-z_0-9]{0,70}", label) else "freeform"
                        for label in labels
                    }
                    reasons = reasons or {"unknown"}
                    terminal_reasons[workpiece.terminal].update(reasons)
            if args.checkpoint:
                continue
            if workpiece.submission is not None:
                task = workpiece.submission.task
                grader = task.grader.mode if isinstance(task.grader, VerifyitGrader) else task.grader.kind
                counts[f"grader:{grader}"] += 1
                counts[f"answer_type:{task.answer_type}"] += 1
            for evidence in workpiece.evidence:
                lowering = (evidence.lowering_cause or "unknown") if evidence.lowering_error else "passed"
                counts[f"lowering:{lowering}"] += 1
                for trial in evidence.solver:
                    outcome = trial.grade.status if trial.grade else "no_grade"
                    counts[f"solver:{trial.cause or outcome}"] += 1
                    if trial.grade and trial.grade.status == "graded" and trial.grade.reward is not None:
                        counts[f"solver_reward:{trial.grade.reward}"] += 1
                for control in evidence.controls:
                    counts["controls:met" if control.met else "controls:unmet"] += 1
                for adversary in evidence.adversary:
                    counts[f"adversary:{adversary.status}"] += 1
            for decision in workpiece.decisions:
                if decision.kind == "incomplete":
                    incomplete.setdefault(str(key), []).extend(decision.reasons)
                if decision.kind in {"abandon", "reject"}:
                    rejection_reasons.setdefault(str(key), []).extend(decision.reasons)
                if decision.kind == "accept":
                    counts[f"band:{decision.band}"] += 1
                counts[f"decision:{decision.kind}"] += 1
                if category := getattr(decision, "category", None):
                    counts[f"rejection:{category}"] += 1
            usage = Counter()
            event_paths = [run / str(key) / "events.jsonl" for run in attempts]
            if original_status in replacements:
                event_paths.append(StoragePath(replacements[original_status]["replacement_event_log"]))
            for events in event_paths:
                if not events.exists():
                    continue
                transcripts.append(str(events))
                try:
                    records = await JsonlSink(str(events)).read()
                except LogFailure:
                    counts["unreadable_transcripts"] += 1
                    usage["unreadable_transcripts"] += 1
                    continue
                usage["readable_transcripts"] += 1
                for record in records:
                    event = record.event
                    if isinstance(event, Retrying):
                        counts["effect_retries"] += 1
                    if isinstance(event, Resolved) and not event.replayed:
                        prompt, completion = tokens(event)
                        counts["completion_tokens"] += completion
                        if args.stage == "p1":
                            counts["prompt_tokens"] += prompt
                            usage.update(prompt_tokens=prompt, completion_tokens=completion)
                        if isinstance(event.request, SolverRollout):
                            counts[f"harness:{event.request.spec.harness}"] += 1
            if args.stage == "p1":
                task_tokens[str(status)] = {"family": family, "terminal": workpiece.terminal, **usage}
    pools = defaultdict(Counter)
    for cohort in receipt:
        pools[cohort["family"]].update(
            {field: cohort["pool"].get(field, 0) for field in ("created", "reused", "reset_failures")}
        )
    pool_statistics = {}
    for family, counts in pools.items():
        acquisitions = counts["created"] + counts["reused"]
        pool_statistics[family] = {
            **counts,
            "reuse_rate": counts["reused"] / acquisitions if acquisitions else None,
        }
    summary = {
        "phase": args.phase,
        "families": here,
        "cohorts": receipt,
        "cohorts_expected": len(cohorts),
        "cohorts_completed": completed,
        "pool_by_family": pool_statistics,
        "transcripts": transcripts,
        "incomplete": incomplete,
        "rejection_reasons": rejection_reasons,
    }
    if args.stage == "p1" and not args.checkpoint:
        summary["task_tokens"] = task_tokens
    if args.stage == "p1":
        summary["terminal_reasons"] = terminal_reasons
        summary["shared_pools"] = [
            json.loads(path.read_text())
            for root in sorted(pool_roots, key=str)
            for path in sorted((root / "shared-pools/*.json").glob(), key=str)
        ]
    if args.job_prefix:
        summary["sandbox_lifetimes"] = sandbox_job_peak(args.job_prefix)
    sample = runs / "sandbox-samples.json"
    if sample.exists():
        summary["sandboxes"] = json.loads(sample.read_text())
    if receipt and completed == len(cohorts) and not args.checkpoint:
        wall = max(item["finished"] for item in receipt) - min(item["started"] for item in receipt)
        completions = sum(counts["completion_tokens"] for counts in here.values())
        summary["wall_seconds"] = wall
        summary["completion_mtok_per_hour"] = completions * 3600 / (wall * 1_000_000)
        summary["largest_pool_peak"] = max(item["pool"].get("peak", 0) for item in receipt)
        summary["sum_of_pool_peaks"] = sum(item["pool"].get("peak", 0) for item in receipt)
    totals = Counter()
    for counts in here.values():
        totals.update(
            {
                name: count
                for name, count in counts.items()
                if name == "scheduled" or name.startswith(("terminal:", "difficulty:", "pass_rate:"))
            }
        )
    summary["totals"] = totals
    suffix = "checkpoint" if args.checkpoint else "report"
    (runs / f"{args.stage}-{suffix}.json").write_text(json.dumps(summary, sort_keys=True, indent=2))
    print(
        f"{args.stage.upper()}_{suffix.upper()}",
        json.dumps(
            {
                key: value
                for key, value in summary.items()
                if key not in {"transcripts", "incomplete", "rejection_reasons", "task_tokens"}
                and (
                    not args.checkpoint
                    or key in {"phase", "totals", "cohorts_expected", "cohorts_completed", "terminal_reasons"}
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
