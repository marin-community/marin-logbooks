# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure private verifier controls for the exact accepted submissions in a review packet."""

import argparse
import asyncio
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path

from iris.cluster.client.job_info import get_job_info
from p1_decon import ROUTES, read, teacher_endpoint, write
from p1_grader_probes import (
    PACKET_JUDGE_EFFORT,
    PACKET_JUDGE_MODEL,
    PACKET_JUDGE_URL,
    WORKSPACE_CONTROL_REWARDS,
    UnexpectedProbeReward,
    checked_controls,
    checked_judge_probes,
    checked_workspace_probes,
    judge_review_probes,
    packet_judge_pin,
)
from p1_quality import quality_profile
from p1_reference_verification import (
    COMPARISON_CONTRACT,
    closed_form_spec,
    comparable_answer,
    reference_format_hint,
    reference_verdict,
    reported_answer,
    solve_messages,
    submitted_reply,
)
from pydantic import TypeAdapter
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret, require_secret
from taskcompendium.grading import grade_remote_judge_answer
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import ConversationTrace, GradingAttempt, TextMessage, VerifyitGrader, judge_spec
from taskforge.driver import source_settings
from taskforge.effects.context import Context
from taskforge.effects.log import EventLog
from taskforge.llm.glm_client import GlmClient
from taskforge.llm.policy import LLMPolicy, LLMProviderConfig
from taskforge.lowering import lower, lowering_settings
from taskforge.model.controls import Candidate
from taskforge.model.workpiece import WORKPIECE
from taskforge.policy import GRADER_BASE_IMAGE, load_policy, parse_overlay
from taskforge.resources.grading import GradeCandidate
from taskforge.stages.quality_replay import GraderProbe
from taskforge.stages.validate import graded
from taskforge.wiring import endpoint_source, install, runtime
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import JudgeSpec, Mode

DEFAULTS = Path("lib/taskforge/src/taskforge/policy/defaults")
OVERLAYS = Path(__file__).with_name("overlays")
CONCURRENCY = 3


def packet_judge_connection():
    return JudgeConnection(
        PACKET_JUDGE_URL,
        require_secret("TOGETHER_API_KEY"),
        default_model=PACKET_JUDGE_MODEL,
        extra_body={"reasoning_effort": PACKET_JUDGE_EFFORT},
    )


async def packet_judge_grade(task, reply, connection):
    spec = judge_spec(task.grader)
    if spec is None or spec.model not in ("", PACKET_JUDGE_MODEL):
        raise ValueError("The submitted JudgeSpec cannot use the packet's pinned verifier")
    conversation = ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=reply)))
    result = await asyncio.to_thread(grade_remote_judge_answer, task, GradingAttempt(conversation), connection)
    if result.status is Outcome.INFRA_ERROR:
        report_transport_failure(spec, result)
    return result


def report_transport_failure(spec: JudgeSpec, result: GradeResult) -> None:
    attempts = (result.detail or {}).get("transport_attempts", ())
    last = attempts[-1] if attempts else {}
    error = (result.error or "").casefold()
    if "incomplete" in error:
        kind = "incomplete_verdict"
    elif "malformed" in error or "contradictory verdict" in error:
        kind = "malformed_verdict"
    elif "timeout" in error or "timed out" in error:
        kind = "provider_timeout"
    elif last.get("status") is not None:
        kind = "provider_http_error"
    else:
        kind = "unclassified_infrastructure"
    print("P1_PACKET_JUDGE_TRANSPORT", spec.api, last.get("status"), kind, flush=True)


def has_current_judge_receipt(path: StoragePath, probes: tuple[GraderProbe, ...] = ()) -> bool:
    if not path.exists():
        return False
    receipt = read(path)
    if receipt.get("judge_connection") != packet_judge_pin():
        return False
    if not probes:
        return True
    measured = receipt["probes"]
    return len(measured) == len(probes) and all(
        row["probe"] == probe.name
        and row["expected"] == probe.expectation.value
        and row["reply_sha256"] == sha256(probe.reply.encode()).hexdigest()
        for row, probe in zip(measured, probes, strict=True)
    )


async def measure_workspace(entry, piece, config, resources, path):
    context = Context(log=EventLog())
    async with context.scope("packet-verifier-controls"):
        install(context, resources)
        task = piece.submission.task
        settings = lowering_settings(config.policy.overlaid(source_settings(piece)))
        spec = lower(task, settings, resources.machines, engine=resources.verifiers.engine)
        records = []
        for control in WORKSPACE_CONTROL_REWARDS:
            result = await graded(
                context, GradeCandidate(spec, Candidate(""), fresh_verifier=True, workspace_control=control)
            )
            records.append(
                {
                    "probe": control.value,
                    "status": result.status.value,
                    "reward": result.reward,
                    "verifier_fresh": result.diagnostics.get("verifier_fresh") is True,
                }
            )
    await context.drain()
    write(
        path,
        {"submission_sha256": entry["final_digest"], "author_role": entry["author_role"], "probes": records},
    )
    print("P1_VERIFIER_CONTROL_MEASURED", entry["family"], len(records), flush=True)


async def measure_judge(entry, piece, probes, connection, path):
    records = []
    for probe in probes:
        result = await packet_judge_grade(piece.submission.task, probe.reply, connection)
        if result.status is Outcome.INFRA_ERROR:
            result = await packet_judge_grade(piece.submission.task, probe.reply, connection)
        if result.status is not Outcome.GRADED or result.reward is None or not isfinite(result.reward):
            raise ValueError(f"Judge did not score {entry['family']} {probe.name}: {result.status}")
        records.append(
            {
                "probe": probe.name,
                "expected": probe.expectation.value,
                "status": result.status.value,
                "reward": result.reward,
                "reply_sha256": sha256(probe.reply.encode()).hexdigest(),
            }
        )
    write(
        path,
        {
            "submission_sha256": entry["final_digest"],
            "author_role": entry["author_role"],
            "judge_connection": packet_judge_pin(),
            "probes": records,
        },
    )
    print("P1_VERIFIER_CONTROL_MEASURED", entry["family"], len(records), flush=True)


async def blind_solve(role, policy, task, count, *, hosted=False, format_hint=""):
    endpoint, model, effort = teacher_endpoint(role, hosted=hosted)
    settings = {
        key.removeprefix("provider."): value
        for key, value in policy.entries.items()
        if key.startswith("provider.") and key not in ("provider.unavailable_wait", "provider.pool")
    }
    provider = TypeAdapter(LLMProviderConfig).validate_python(
        {**settings, "model": model, "max_attempts": 1, "hold_timeout": 0}
    )
    messages = solve_messages(task)
    if format_hint:
        messages.append({"role": "user", "content": format_hint})
    async with GlmClient(endpoint, provider, limit_output=False, effort=effort) as client:
        replies = await asyncio.gather(
            *(
                client.complete(
                    messages, LLMPolicy(max_tokens=8192, max_continuations=0, temperature=0.3, top_p=1.0), {"tools": []}
                )
                for _ in range(count)
            )
        )
    return model, [reply.content for reply in replies]


async def measure_reference(entry, piece, check, config, resources, path, connection, *, hosted=False):
    task = piece.submission.task
    evidence = piece.evidence_for(piece.submission)
    if evidence is None or evidence.difficulty is None:
        raise ValueError("Independent reference verification requires final-version counterpart evidence")
    author = entry["author_role"]
    counterpart = "mistral" if author == "deepseek" else "deepseek"
    trials = [trial for trial in evidence.solver if trial.grade is not None and trial.grade.status is Outcome.GRADED]
    answers = [trial.final_reply for trial in trials]
    counterpart_values = tuple(
        comparable_answer(check, submitted_reply(task, answer)) if answer else None for answer in answers
    )
    hint = reference_format_hint(check)
    used_format_hint = False
    if len(counterpart_values) == evidence.difficulty.measured_trials and all(counterpart_values):
        counterpart_model = ROUTES[counterpart][1]
        counterpart_origin = "validation"
    else:
        counterpart_model, answers = await blind_solve(
            counterpart, config.policy, task, evidence.difficulty.measured_trials, hosted=hosted, format_hint=hint
        )
        counterpart_origin = "fresh_replay"
        used_format_hint = True
        counterpart_values = tuple(comparable_answer(check, submitted_reply(task, answer)) for answer in answers)
    independent_model, (reply,) = await blind_solve(author, config.policy, task, 1, hosted=hosted)
    independent_value = comparable_answer(check, submitted_reply(task, reply))
    if independent_value is None:
        used_format_hint = True
        independent_model, (reply,) = await blind_solve(author, config.policy, task, 1, hosted=hosted, format_hint=hint)
        independent_value = comparable_answer(check, submitted_reply(task, reply))
    if isinstance(check, JudgeSpec):
        grade = await packet_judge_grade(task, reply, connection)
    else:
        context = Context(log=EventLog())
        async with context.scope("independent-reference"):
            install(context, resources)
            settings = lowering_settings(config.policy.overlaid(source_settings(piece)))
            spec = lower(task, settings, resources.machines, engine=resources.verifiers.engine)
            grade = await graded(context, GradeCandidate(spec, Candidate(reply), fresh_verifier=True))
        await context.drain()
    if grade.status is not Outcome.GRADED or grade.reward is None:
        raise ValueError(f"Independent reference verification did not grade: {grade.status}")
    verdict = reference_verdict(check, counterpart_values, independent_value, grade.reward)
    write(
        path,
        {
            "submission_sha256": entry["final_digest"],
            "counterpart_model": counterpart_model,
            "counterpart_origin": counterpart_origin,
            "comparison_contract": COMPARISON_CONTRACT,
            "restated_answer_format": used_format_hint,
            "counterpart_answers": [reported_answer(check, answer) for answer in counterpart_values],
            "independent_model": independent_model,
            "independent_answer": reported_answer(check, independent_value),
            "independent_reward": grade.reward,
            "verdict": verdict,
            **({"judge_connection": packet_judge_pin()} if isinstance(check, JudgeSpec) else {}),
        },
    )
    print("P1_REFERENCE_VERIFICATION", entry["family"], verdict, flush=True)


def current_workpiece(entry):
    piece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
    if piece.submission is None or piece.submission.digest != entry["final_digest"]:
        raise ValueError("The verifier audit received a different task version")
    return piece


def judge_entry(entry):
    piece = current_workpiece(entry)
    task = piece.submission.task
    if not isinstance(task.grader, VerifyitGrader) or task.grader.mode != Mode.JUDGE:
        return piece, ()
    _, reference = checked_controls(piece, entry)
    return piece, judge_review_probes(task, reference.reply, quality_profile(entry["family"]))


def workspace_entry(entry):
    piece = current_workpiece(entry)
    grader = piece.submission.task.grader
    if not isinstance(grader, VerifyitGrader) or grader.mode != Mode.WORKSPACE_STATE:
        raise ValueError("Workspace audit requires a workspace_state accepted index")
    return piece


def seal(entries, receipts: StoragePath, destination: StoragePath, *, workspace: bool = False) -> None:
    """Index exact versions with passing measured judge or workspace controls."""
    retained, withheld = [], []
    for entry in entries:
        if workspace:
            workspace_entry(entry)
            probes = ()
        else:
            _, probes = judge_entry(entry)
        if workspace or probes:
            role, digest = entry["author_role"], entry["final_digest"]
            receipt = read(receipts / role / f"{digest}.json")
            try:
                if workspace:
                    checked_workspace_probes(receipt, digest, role)
                else:
                    checked_judge_probes(receipt, digest, role, probes, require_pin=True)
            except UnexpectedProbeReward as error:
                withheld.append({**entry, "probe": error.probe, "reward": error.reward})
                continue
        retained.append(entry)
    if len({entry["proposal"] for entry in retained}) != len(retained):
        raise ValueError("The screened verifier index has duplicate proposals")
    kind = "workspace" if workspace else "judge"
    files = {
        destination: retained,
        destination.parent
        / f"{kind}-control-screen.json": {
            "submitted": len(entries),
            "retained": dict(Counter(entry["family"] for entry in retained)),
            "withheld": withheld,
        },
    }
    for file, contents in files.items():
        if file.exists() and read(file) != contents:
            raise ValueError("The screened verifier index is immutable")
    for file, contents in files.items():
        write(file, contents)
    print(f"P1_{kind.upper()}_CONTROL_SCREEN", len(entries), len(retained), len(withheld), flush=True)


async def audit(args, entries):
    job = get_job_info()
    if job is None:
        raise RuntimeError("Packet JudgeSpec controls require in-region Iris")
    selected = {"deepseek": [], "mistral": []}
    for entry in entries:
        if args.reference:
            piece = current_workpiece(entry)
            probes = closed_form_spec(piece.submission.task)
            if (
                probes is None
                or piece.difficulty is None
                or (not args.force_reference_audit and piece.difficulty.counterpart_pass_rate != 0)
            ):
                continue
        elif args.workspace:
            piece, probes = workspace_entry(entry), ()
        else:
            piece, probes = judge_entry(entry)
            if not probes:
                continue
        selected[entry["author_role"]].append((entry, piece, probes))
    if args.limit is not None:
        selected = {role: rows[: args.limit] for role, rows in selected.items()}
    connection = (
        packet_judge_connection()
        if not args.workspace
        and (
            not args.reference or any(isinstance(check, JudgeSpec) for rows in selected.values() for _, _, check in rows)
        )
        else None
    )
    counts = Counter()
    defaults = load_policy(DEFAULTS)
    for role, rows in selected.items():
        shard = rows[job.task_index :: job.num_tasks]
        if not shard:
            continue
        if not (args.workspace or args.reference):
            for start in range(0, len(shard), CONCURRENCY):
                jobs = []
                for entry, piece, probes in shard[start : start + CONCURRENCY]:
                    path = args.output / role / f"{entry['final_digest']}.json"
                    if not has_current_judge_receipt(path, probes):
                        jobs.append(measure_judge(entry, piece, probes, connection, path))
                    counts[entry["family"]] += 1
                await asyncio.gather(*jobs)
            continue
        overlay = parse_overlay((args.overlays / f"{role}-author.json").read_text())
        images = (GRADER_BASE_IMAGE,)
        if args.workspace:
            images = (
                *images,
                *sorted(
                    {piece.submission.task.environment_requirements.docker_image for _, piece, _ in rows}
                    - {GRADER_BASE_IMAGE, None}
                ),
            )
        policy = defaults.overlaid(
            {
                **overlay,
                "judge.model": "",
                "judge.relay_job": "",
                "adversary.roster": [],
                "sandbox.task_images": images,
            }
        )
        route, model, _ = ROUTES[role]
        endpoint = endpoint_source(None, route, get_secret("GLM_API_KEY") or "unused", model, "high")
        async with runtime(policy, "S", endpoint, "") as (config, resources):
            for start in range(0, len(shard), CONCURRENCY):
                jobs = []
                for entry, piece, probes in shard[start : start + CONCURRENCY]:
                    path = args.output / role / f"{entry['final_digest']}.json"
                    if args.reference and isinstance(probes, JudgeSpec):
                        needs_measurement = not has_current_judge_receipt(path)
                    else:
                        needs_measurement = not path.exists()
                    if needs_measurement:
                        if args.reference:
                            jobs.append(
                                measure_reference(
                                    entry,
                                    piece,
                                    probes,
                                    config,
                                    resources,
                                    path,
                                    connection,
                                    hosted=args.hosted_teachers,
                                )
                            )
                        else:
                            jobs.append(measure_workspace(entry, piece, config, resources, path))
                    counts[entry["family"]] += 1
                await asyncio.gather(*jobs)
    print("P1_JUDGE_CONTROL_COUNTS", dict(counts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=StoragePath, action="append", required=True)
    parser.add_argument("--output", type=StoragePath, required=True)
    parser.add_argument("--overlays", type=Path, default=OVERLAYS)
    parser.add_argument("--workspace", action="store_true", help="Run fresh workspace oracle and no-op controls")
    parser.add_argument("--reference", action="store_true", help="Verify zero-pass closed-form references independently")
    parser.add_argument(
        "--hosted-teachers", action="store_true", help="Use the approved hosted DeepSeek and Mistral pair"
    )
    parser.add_argument("--force-reference-audit", action="store_true", help="Audit every supplied closed-form task")
    parser.add_argument("--limit", type=int, help="Judge tasks per author role for a canary")
    parser.add_argument("--seal-index", type=StoragePath, help="Screen existing measurements into an exact index")
    args = parser.parse_args()
    if args.reference and (args.workspace or args.seal_index):
        parser.error("Reference verification runs independently of workspace and judge control sealing")
    entries = [entry for index in args.index for entry in read(index)]
    if not entries or len(entries) != len({entry["workpiece"] for entry in entries}):
        raise ValueError("The judge audit requires a nonempty, distinct accepted workpiece list")
    if args.seal_index is not None:
        if get_job_info() is None:
            raise RuntimeError("Verifier control index sealing requires in-region Iris")
        seal(entries, args.output, args.seal_index, workspace=args.workspace)
    else:
        asyncio.run(audit(args, entries))


if __name__ == "__main__":
    main()
