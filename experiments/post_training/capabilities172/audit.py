# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit native first answers, metrics, and optionally consumed group events.

Read FineStore exports and local TaskSpec parquet files. Generated
rollouts are never treated as optimizer batches without disposition evidence.
"""

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import click
import pyarrow.parquet as pq
from finestore.rl.rollouts import RolloutRecord, iter_rollouts
from finestore.rl.run_records import read_attempt_metrics, read_attempts, run_records_root
from taskcompendium.models import ConversationInput, StatedFormat, TaskSpec, TextMessage, VerifyitGrader
from verifyit.adapters.completion import final_text


@dataclass(frozen=True)
class Expected:
    task_id: str
    domain: str
    answer: str
    prompt: tuple[tuple[str, str], ...] = ()


def read_tasks(path: Path) -> dict[str, Expected]:
    """Read only the declared single-answer, case-sensitive exact task contract."""
    if not path.is_file():
        raise ValueError(f"Missing local task parquet: {path}")
    result = {}
    for batch in pq.ParquetFile(path).iter_batches(columns=["task_spec"], batch_size=256):
        for raw in batch.column(0).to_pylist():
            task = TaskSpec.model_validate_json(raw)
            if not isinstance(task.answer_format, StatedFormat) or not isinstance(task.grader, VerifyitGrader):
                raise ValueError(f"Unsupported answer or grader contract: {task.id}")
            params = task.grader.parameters
            expected = params.get("expected")
            if (
                task.grader.mode != "exact"
                or not isinstance(expected, list)
                or len(expected) != 1
                or not isinstance(expected[0], str)
                or not expected[0].strip()
                or params.get("ignore_case", False)
                or params.get("ignore_whitespace", False)
                or params.get("substring", False)
            ):
                raise ValueError(f"Unsupported exact-answer options: {task.id}")
            if task.id in result:
                raise ValueError(f"Duplicate task ID in {path}: {task.id}")
            if not isinstance(task.context, ConversationInput) or not task.context.events:
                raise ValueError(f"Missing prompt: {task.id}")
            prompt = []
            for event in task.context.events:
                if not isinstance(event, TextMessage):
                    raise ValueError(f"Expected a text-only prompt: {task.id}")
                prompt.append((event.role, event.content))
            result[task.id] = Expected(task.id, task.source.dataset.rsplit("/", 1)[-1], expected[0], tuple(prompt))
    if not result:
        raise ValueError(f"Empty task parquet: {path}")
    return result


def _first_answer(row: RolloutRecord, expected: Expected, max_prompt: int, max_response: int, max_request: int) -> dict:
    generations = [
        message for conversation in row.conversations for message in conversation.messages if message.generation
    ]
    if not generations:
        return {"task_id": row.attempt.task_id, "missing_generation": True}
    prompt = tuple(
        (m.message.role, m.message.content)
        for c in row.conversations
        for m in c.messages
        if not m.generation and m.message
    )
    first = generations[0]
    generation = first.generation
    assert generation is not None
    content = first.message.content if first.message and first.message.content is not None else ""
    visible = final_text(content)
    if "<|start_think|>" in visible or "<think>" in visible:
        visible = ""
    exact = visible.strip() == expected.answer.strip()
    raw_reward = row.attempt.outcome.reward
    reward = raw_reward if raw_reward is not None and math.isfinite(raw_reward) else None
    grades = [
        {
            "source": grade.source.value,
            "status": grade.status.value,
            "score": grade.score if grade.score is not None and math.isfinite(grade.score) else None,
        }
        for grade in row.attempt.grades
    ]
    task_grades = [grade for grade in grades if grade["source"] == "task_grading"]
    # A generation can stop normally without submitting any visible answer.
    # Reconcile only explicit failures with a matching zero reward and grade.
    empty_submission = (
        generation.stop_reason in ("length", "stop")
        and row.attempt.stop_reason == generation.stop_reason
        and not visible.strip()
        and not exact
        and (generation.stop_reason == "length" or not content.strip())
        and reward == 0.0
        and row.attempt.outcome.status.value == "submission_failure"
        and len(task_grades) == 1
        and task_grades[0]["status"] == "submission_failure"
        and task_grades[0]["score"] == 0.0
    )
    prompt_tokens = len(generation.prompt_token_ids)
    response_tokens = len(generation.response_token_ids)
    return {
        "task_id": row.attempt.task_id,
        "prompt_matched": prompt == expected.prompt,
        "native_uid": row.attempt.native_uid,
        "group_id": row.attempt.group_id,
        "policy_step": row.attempt.policy_step,
        "repetition_index": row.attempt.repetition_index,
        "domain": expected.domain,
        "finish": generation.stop_reason,
        "attempt_finish": row.attempt.stop_reason,
        "generations": len(generations),
        "visible": visible,
        "expected": expected.answer,
        "exact_trimmed_visible": exact,
        "exact_and_normal_stop": exact and generation.stop_reason == "stop",
        "native_reward": reward,
        "native_status": row.attempt.outcome.status.value,
        "native_grades": grades,
        "empty_length_failure": empty_submission and generation.stop_reason == "length",
        "empty_stop_failure": empty_submission and generation.stop_reason == "stop",
        "exact_at_limit": (
            exact
            and reward == 1.0
            and generation.stop_reason == "length"
            and row.attempt.stop_reason == "length"
            and response_tokens == max_response
            and row.attempt.outcome.status.value == "graded"
        ),
        "task_grade_agrees_with_exact": (
            empty_submission
            or (
                len(task_grades) == 1
                and task_grades[0]["status"] == "graded"
                and task_grades[0]["score"] in (0.0, 1.0)
                and bool(task_grades[0]["score"]) == exact
            )
        ),
        "reward_agrees_with_exact": reward in (0.0, 1.0) and bool(reward) == exact,
        "reward_agrees_with_normal_stop_exact": (
            reward in (0.0, 1.0) and bool(reward) == (exact and generation.stop_reason == "stop")
        ),
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
        "prompt_over_budget": prompt_tokens > max_prompt,
        "response_over_budget": response_tokens > max_response,
        "request_over_budget": prompt_tokens + response_tokens > max_request,
    }


def _totals(answers: list[dict]) -> dict:
    complete = [answer for answer in answers if not answer.get("missing_generation")]
    return {
        "rollouts": len(answers),
        "missing_generation": len(answers) - len(complete),
        "prompt_mismatches": sum(not item["prompt_matched"] for item in complete),
        "empty_stop_failures": sum(answer["empty_stop_failure"] for answer in complete),
        "empty_length_failures": sum(answer["empty_length_failure"] for answer in complete),
        "exact": sum(answer["exact_trimmed_visible"] for answer in complete),
        "normal_stop_exact": sum(answer["exact_and_normal_stop"] for answer in complete),
        "reward_disagreements": sum(not answer["reward_agrees_with_exact"] for answer in complete),
        "task_grade_disagreements_or_missing": sum(not answer["task_grade_agrees_with_exact"] for answer in complete),
        "exact_at_limit": sum(answer["exact_at_limit"] for answer in complete),
        "normal_stop_disagreements": sum(not answer["reward_agrees_with_normal_stop_exact"] for answer in complete),
        "multiple_generations": sum(answer["generations"] != 1 for answer in complete),
        "finish": dict(Counter(answer["finish"] for answer in complete)),
        "prompt_tokens": sum(answer["prompt_tokens"] for answer in complete),
        "response_tokens": sum(answer["response_tokens"] for answer in complete),
        "prompt_over_budget": sum(answer["prompt_over_budget"] for answer in complete),
        "response_over_budget": sum(answer["response_over_budget"] for answer in complete),
        "request_over_budget": sum(answer["request_over_budget"] for answer in complete),
    }


def _dispositions(path: Path, child: str, execution: str) -> list[dict]:
    """Read a job-scoped Finelog JSONL with original body/attribute columns."""
    events = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("job_id") != child or row.get("execution_id") != execution:
            raise ValueError("Disposition export is missing the requested child/execution scope or mixes scopes")
        attributes = row["attributes_json"]
        body = row["body_json"]
        attributes = json.loads(attributes) if isinstance(attributes, str) else attributes
        body = json.loads(body) if isinstance(body, str) else body
        if attributes.get("disposition") == "consumed":
            event = {
                key: body[key]
                for key in ("uid", "rollout_policy_step", "batch_id", "trajectory_count", "response_tokens")
            }
            events.append(event)
    return events


def _finite_value(value: object) -> int | float | None:
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def analyze(
    records: list[RolloutRecord],
    train: dict[str, Expected],
    evaluations: dict[str, dict[str, Expected]],
    metrics: dict[int, dict],
    updates: int,
    dispositions: list[dict] | None = None,
    groups_per_update: int = 128,
    samples_per_group: int = 4,
    max_prompt: int = 1024,
    max_response: int = 1024,
    max_request: int = 2048,
    expected_eval: set[tuple[str, int]] | None = None,
) -> dict:
    """Analyze native rows, retaining unanswered or unmatched evidence as gaps."""
    issues = []
    train_groups = defaultdict(list)
    eval_answers = defaultdict(dict)
    evaluations_seen = set()
    training_answers = []
    retry_count = 0
    retried_groups = set()
    for row in records:
        attempt = row.attempt
        if attempt.retry_index:
            retry_count += 1
            if attempt.phase == "train":
                retried_groups.add((attempt.native_uid, attempt.policy_step))
            continue
        if attempt.phase == "train":
            expected = train.get(attempt.task_id)
            if expected is None:
                issues.append(f"Unknown training task {attempt.task_id}")
                continue
            answer = _first_answer(row, expected, max_prompt, max_response, max_request)
            training_answers.append(answer)
            train_groups[(attempt.native_uid, attempt.policy_step, attempt.group_id)].append(answer)
        elif attempt.phase == "eval" and attempt.evaluation in evaluations:
            expected = evaluations[attempt.evaluation].get(attempt.task_id)
            if expected is None:
                issues.append(f"Unknown {attempt.evaluation} task {attempt.task_id}")
                continue
            key = (attempt.evaluation, attempt.evaluation_step)
            evaluations_seen.add(key)
            if attempt.task_id in eval_answers[key] or attempt.repetition_index != 0:
                issues.append(f"Duplicate or extra evaluation answer {key}/{attempt.task_id}")
                continue
            eval_answers[key][attempt.task_id] = _first_answer(row, expected, max_prompt, max_response, max_request)

    incomplete_groups = []
    generated = defaultdict(list)
    joinable = defaultdict(list)
    for (uid, policy_step, group_id), answers in train_groups.items():
        if len(answers) != samples_per_group or {a.get("repetition_index") for a in answers} != set(
            range(samples_per_group)
        ):
            incomplete_groups.append(
                {"uid": uid, "policy_step": policy_step, "group_id": group_id, "samples": len(answers)}
            )
            continue
        if len({a.get("task_id") for a in answers}) != 1:
            issues.append(f"Multiple tasks in generated group {uid}/{policy_step}/{group_id}")
            continue
        if (uid, policy_step) not in retried_groups:
            joinable[(uid, policy_step)].append(answers)
        generated[str(policy_step)].append(answers)

    metric_summary = {}
    for step in range(1, updates + 1):
        values = metrics.get(step, {})
        required = ("policy/raw_grad_norm", "policy/policy_loss", "policy/final_loss")
        losses = {key: value for key, value in values.items() if key.startswith("loss/")}
        finite = all(isinstance(values.get(key), (int, float)) and math.isfinite(values[key]) for key in required)
        finite = (
            finite
            and bool(losses)
            and all(isinstance(value, (int, float)) and math.isfinite(value) for value in losses.values())
        )
        completed = values.get("trainer/global_step") == step
        metric_summary[str(step)] = {
            "completed": completed,
            "finite": finite,
            "required": {key: _finite_value(values.get(key)) for key in required},
            "losses": {key: _finite_value(value) for key, value in losses.items()},
            "metric_attempt_ids": values.get("metric_attempt_ids", {}),
        }
        if not completed or not finite:
            issues.append(f"Incomplete or nonfinite training metrics at update {step}")
    if incomplete_groups:
        issues.append(f"{len(incomplete_groups)} incomplete generated first-attempt groups")

    eval_summary = {}
    for panel, step in sorted(evaluations_seen, key=lambda item: (item[0], -1 if item[1] is None else item[1])):
        found = eval_answers[(panel, step)]
        missing = set(evaluations[panel]) - found.keys()
        if missing:
            issues.append(f"{panel} step {step}: missing {len(missing)} tasks")
        eval_summary[f"{panel}@{step}"] = {
            **_totals(list(found.values())),
            "expected": len(evaluations[panel]),
            "missing_task_ids": sorted(missing),
        }
    for panel in evaluations:
        if not any(name == panel for name, _ in evaluations_seen):
            issues.append(f"No native evaluation rows for {panel}")
    if expected_eval is None:
        issues.append("Expected evaluation checkpoints were not declared")
    else:
        for panel, step in expected_eval:
            if (panel, step) not in evaluations_seen:
                issues.append(f"Missing required evaluation {panel} step {step}")

    consumed_summary = None
    if dispositions is not None:
        consumed = defaultdict(list)
        seen = set()
        for event in dispositions:
            key = (event["uid"], event["rollout_policy_step"])
            batch = event["batch_id"]
            if key in seen:
                issues.append(f"Duplicate consumed disposition: {key}")
                continue
            seen.add(key)
            candidates = joinable.get(key, [])
            if len(candidates) != 1:
                issues.append(f"No unique first-attempt group for consumed UID/policy {key}")
                continue
            group = candidates[0]
            if event["trajectory_count"] != samples_per_group:
                issues.append(f"Unexpected trajectory count for {key}")
            if any(answer.get("missing_generation") for answer in group):
                issues.append(f"Missing generation in consumed group {key}")
                continue
            if sum(answer["response_tokens"] for answer in group) != event["response_tokens"]:
                issues.append(f"Response token mismatch for consumed group {key}")
            consumed[batch].append(group)
        consumed_summary = {}
        for batch in range(1, updates + 1):
            groups = consumed.get(batch, [])
            by_domain = defaultdict(Counter)
            for group in groups:
                if len({answer["domain"] for answer in group}) != 1:
                    issues.append(f"Mixed domain in consumed batch {batch}")
                    continue
                scores = [answer["native_reward"] for answer in group]
                domain = group[0]["domain"]
                by_domain[domain]["groups"] += 1
                by_domain[domain]["mixed_binary_reward_groups"] += (
                    all(score in (0.0, 1.0) for score in scores) and len(set(scores)) > 1
                )
                by_domain[domain]["responses"] += len(group)
                by_domain[domain]["response_tokens"] += sum(answer["response_tokens"] for answer in group)
            if len(groups) != groups_per_update:
                issues.append(f"Batch {batch} has {len(groups)}/{groups_per_update} consumed groups")
            consumed_summary[str(batch)] = {
                "groups": len(groups),
                "by_domain": {domain: dict(counts) for domain, counts in by_domain.items()},
            }
        for batch in consumed:
            if batch not in range(1, updates + 1):
                issues.append(f"Unexpected consumed batch ID {batch}")

    eval_rows = [answer for by_task in eval_answers.values() for answer in by_task.values()]
    all_answers = training_answers + eval_rows
    total = _totals(all_answers)
    # The training contract compares the visible text. The evaluation also requires a normal stop.
    if total["normal_stop_disagreements"] != total["exact_at_limit"]:
        issues.append("Reward differs from normal-stop scoring outside a verified exact answer at the token cap")
    if any(
        total[key]
        for key in (
            "missing_generation",
            "multiple_generations",
            "prompt_mismatches",
            "reward_disagreements",
            "task_grade_disagreements_or_missing",
            "prompt_over_budget",
            "response_over_budget",
            "request_over_budget",
        )
    ):
        issues.append("First-answer, reward, or token-budget checks contain discrepancies")
    return {
        "issues": issues,
        "verified": not issues and dispositions is not None,
        "notes": [
            "The generated group count includes prefetched prompts.",
            "Mixed rewards indicate potential RLOO signal. Actual loss masks need separate evidence.",
            "The consumption join skips retried groups because the selected attempt is unknown.",
            "Exact uses the trimmed reply after inline reasoning. Normal-stop exact is separate.",
        ],
        "first_answers": {
            "all": total,
            "training": _totals(training_answers),
            "evaluation": _totals(eval_rows),
            "disagreements": [
                answer
                for answer in all_answers
                if answer.get("missing_generation")
                or not answer.get("reward_agrees_with_normal_stop_exact", False)
                or not answer.get("reward_agrees_with_exact", False)
                or not answer.get("task_grade_agrees_with_exact", False)
            ][:20],
        },
        "evaluation_panels": eval_summary,
        "generated_groups_by_policy_step": {step: len(groups) for step, groups in sorted(generated.items())},
        "incomplete_generated_groups": incomplete_groups,
        "retry_rows_excluded": retry_count,
        "metrics_by_update": metric_summary,
        "consumed": (
            consumed_summary
            if dispositions is not None
            else {"status": "unverified", "reason": "No scoped disposition events supplied"}
        ),
    }


def decisions(
    records: list[RolloutRecord],
    train: dict[str, Expected],
    evaluations: dict[str, dict[str, Expected]],
    dispositions: list[dict],
) -> list[dict]:
    """Produce analysis rows from a verified one-answer run and its optimizer join."""
    consumed = {(e["uid"], e["rollout_policy_step"]): e["batch_id"] for e in dispositions}
    result = []
    for row in records:
        attempt = row.attempt
        if attempt.retry_index:
            continue
        tasks = train if attempt.phase == "train" else evaluations[attempt.evaluation or ""]
        answer = _first_answer(row, tasks[attempt.task_id], 1024, 1024, 2048)
        batch = consumed.get((attempt.native_uid, attempt.policy_step)) if attempt.phase == "train" else None
        answer.update(
            phase=attempt.phase, evaluation=attempt.evaluation, evaluation_step=attempt.evaluation_step, batch=batch
        )
        result.append(answer)
    return result


@click.command()
@click.option("--exports", type=str, required=True)
@click.option("--attempt-id", required=True)
@click.option("--decision-output", type=click.Path(path_type=Path, dir_okay=False))
@click.option("--train-parquet", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option(
    "--evaluation", "evaluation_specs", multiple=True, required=True, help="PROFILE=LOCAL_PARQUET; repeat for each panel"
)
@click.option(
    "--expect-evaluation",
    "expected_evaluations",
    multiple=True,
    required=True,
    help="PROFILE@STEP; repeat for every expected checkpoint of every panel",
)
@click.option("--updates", type=click.IntRange(min=1), required=True)
@click.option("--dispositions-jsonl", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--child-job-id")
@click.option("--execution-id")
@click.option("--groups-per-update", type=click.IntRange(min=1), default=128)
@click.option("--samples-per-group", type=click.IntRange(min=1), default=4)
@click.option("--max-prompt-tokens", type=click.IntRange(min=1), default=1024)
@click.option("--max-response-tokens", type=click.IntRange(min=1), default=1024)
@click.option("--max-request-tokens", type=click.IntRange(min=1), default=2048)
def main(
    exports: str,
    attempt_id: str,
    decision_output: Path | None,
    train_parquet: Path,
    evaluation_specs: tuple[str, ...],
    expected_evaluations: tuple[str, ...],
    updates: int,
    dispositions_jsonl: Path | None,
    child_job_id: str | None,
    execution_id: str | None,
    groups_per_update: int,
    samples_per_group: int,
    max_prompt_tokens: int,
    max_response_tokens: int,
    max_request_tokens: int,
) -> None:
    """Audit one native export and emit the results as JSON."""
    try:
        attempts = read_attempts(exports)
        if attempt_id not in attempts:
            raise ValueError(f"Unknown native attempt {attempt_id}")
        evaluations = {}
        for spec in evaluation_specs:
            name, separator, path = spec.partition("=")
            if not separator or not name or name in evaluations:
                raise ValueError(f"Expected unique PROFILE=LOCAL_PARQUET: {spec}")
            evaluations[name] = read_tasks(Path(path))
        expected_eval = set()
        for entry in expected_evaluations:
            name, separator, step = entry.rpartition("@")
            if not separator or name not in evaluations or not step.isdigit() or (name, int(step)) in expected_eval:
                raise ValueError(f"Expected unique declared PROFILE@STEP: {entry}")
            expected_eval.add((name, int(step)))
        dispositions = None
        if dispositions_jsonl:
            if not child_job_id or not execution_id:
                raise ValueError("Disposition events require --child-job-id and --execution-id")
            dispositions = _dispositions(dispositions_jsonl, child_job_id, execution_id)
        records = list(iter_rollouts(run_records_root(exports), attempt_id=attempt_id))
        train = read_tasks(train_parquet)
        result = analyze(
            records,
            train,
            evaluations,
            read_attempt_metrics(exports, attempt_id),
            updates,
            dispositions,
            groups_per_update,
            samples_per_group,
            max_prompt_tokens,
            max_response_tokens,
            max_request_tokens,
            expected_eval,
        )
        result["attempt_id"] = attempt_id
        receipt = attempts[attempt_id].result
        result["native_attempt_state"] = receipt.state.value if receipt else None
        if result["native_attempt_state"] != "succeeded":
            result["issues"].append("Native attempt does not have a succeeded receipt")
            result["verified"] = False
        click.echo(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        if not result["verified"]:
            raise click.ClickException("Audit incomplete or contains discrepancies")
        if decision_output:
            assert dispositions is not None
            with decision_output.open("x") as stream:
                for answer in decisions(records, train, evaluations, dispositions):
                    stream.write(json.dumps(answer, allow_nan=False) + "\n")
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
