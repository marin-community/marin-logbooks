# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit real local FineStore rollout fixtures without contacting a cluster."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.rollouts import (
    ChatMessage,
    GradeStatus,
    ModelGeneration,
    RolloutAttempt,
    RolloutConversation,
    RolloutGrade,
    RolloutLog,
    RolloutMessage,
    RolloutOutcome,
    RolloutRecord,
    iter_rollouts,
)

from experiments.post_training.capabilities172 import audit, materialize
from experiments.post_training.capabilities172.transfer_client import Budget
from experiments.post_training.hierarchy163.data import task


def _record(rollout_id, uid, group, repetition, answer, reward, *, phase="train", evaluation=None, step=None):
    attempt = RolloutAttempt(
        attempt_id="attempt",
        rollout_id=rollout_id,
        phase=phase,
        evaluation=evaluation,
        evaluation_step=step,
        policy_step=1 if phase == "train" else None,
        group_id=group,
        repetition_index=repetition,
        retry_index=0,
        finished_at_ms=1,
        task_id="task",
        native_uid=uid,
        harness="single_turn",
        sampling_json="{}",
        stop_reason="stop",
        grades=[
            RolloutGrade(source="task_grading", status="graded", score=reward, verdict="pass" if reward else "fail")
        ],
        outcome=RolloutOutcome(status="graded", reward=reward),
    )
    generation = ModelGeneration(
        prompt_token_ids=[1, 2], response_token_ids=[3], request_options_json="{}", stop_reason="stop"
    )
    conversation = RolloutConversation(
        attempt_id="attempt",
        rollout_id=rollout_id,
        conversation_index=0,
        messages=[RolloutMessage(message=ChatMessage(role="assistant", content=answer), generation=generation)],
    )
    return RolloutRecord(attempt, (conversation,))


def _fixture(tmp_path):
    root = tmp_path / "records"
    records = [_record(f"rollout-{i}", "uid-a", "group-a", i, "42" if i % 2 else "41", float(i % 2)) for i in range(4)]
    records += [_record(f"prefetch-{i}", "uid-b", "group-b", i, "41", 0.0) for i in range(4)]
    records.append(_record("eval", "uid-e", "group-e", 0, " 42 ", 1.0, phase="eval", evaluation="eval/", step=0))
    log = RolloutLog(str(root))
    log.write(records, {})
    log.close()
    return list(iter_rollouts(str(root), attempt_id="attempt"))


def _metrics():
    return {
        1: {
            "trainer/global_step": 1,
            "policy/raw_grad_norm": 0.1,
            "policy/policy_loss": 0.2,
            "policy/final_loss": 0.3,
            "loss/policy": 0.2,
        }
    }


def test_consumption_is_joined_by_native_uid_and_policy_step_not_prefetch(tmp_path):
    records = _fixture(tmp_path)
    tasks = {"task": audit.Expected("task", "arithmetic", "42")}
    events = [{"uid": "uid-a", "rollout_policy_step": 1, "batch_id": 1, "trajectory_count": 4, "response_tokens": 4}]
    result = audit.analyze(
        records, tasks, {"eval/": tasks}, _metrics(), 1, events, groups_per_update=1, expected_eval={("eval/", 0)}
    )
    assert result["verified"], result["issues"]
    assert result["generated_groups_by_policy_step"] == {"1": 2}
    assert result["consumed"]["1"]["groups"] == 1
    assert result["consumed"]["1"]["by_domain"]["arithmetic"]["mixed_binary_reward_groups"] == 1
    assert result["first_answers"]["all"]["exact"] == 3
    decisions = audit.decisions(records, tasks, {"eval/": tasks}, events)
    assert sum(x["batch"] == 1 for x in decisions) == 4
    assert [x["evaluation_step"] for x in decisions if x["phase"] == "eval"] == [0]
    mismatched = audit.Expected("task", "arithmetic", "42", (("system", "Choose 42"),))
    assert not audit._first_answer(records[0], mismatched, materialize.VALIDATION_BUDGET)["prompt_matched"]
    assert result["evaluation_panels"]["eval/@0"]["missing_task_ids"] == []
    unverified = audit.analyze(
        records, tasks, {"eval/": tasks}, _metrics(), 1, groups_per_update=1, expected_eval={("eval/", 0)}
    )
    assert not unverified["verified"]
    assert unverified["consumed"]["status"] == "unverified"


def test_missing_checkpoint_bad_token_join_and_bad_rewards_are_failures(tmp_path):
    records = _fixture(tmp_path)
    tasks = {"task": audit.Expected("task", "arithmetic", "42")}
    events = [{"uid": "uid-a", "rollout_policy_step": 1, "batch_id": 1, "trajectory_count": 4, "response_tokens": 5}]
    result = audit.analyze(
        records, tasks, {"eval/": tasks}, _metrics(), 1, events, groups_per_update=1, expected_eval={("eval/", 1)}
    )
    assert not result["verified"]
    assert any("Missing required evaluation" in issue for issue in result["issues"])
    assert any("Response token mismatch" in issue for issue in result["issues"])
    first = next(row for row in records if row.attempt.rollout_id == "rollout-0")
    changed = first.attempt.model_copy(update={"outcome": RolloutOutcome(status="graded", reward=1.0)})
    rows = [RolloutRecord(changed, first.conversations) if row is first else row for row in records]
    result = audit.analyze(
        rows, tasks, {"eval/": tasks}, _metrics(), 1, events, groups_per_update=1, expected_eval={("eval/", 0)}
    )
    assert result["first_answers"]["training"]["reward_disagreements"] == 1


def test_disposition_scope_is_checked_and_nonconsumed_events_are_ignored(tmp_path):
    path = tmp_path / "events.jsonl"
    body = {"uid": "uid-a", "rollout_policy_step": 1, "batch_id": 1, "trajectory_count": 4, "response_tokens": 4}
    row = {
        "job_id": "/owner/job",
        "execution_id": "execution",
        "body_json": json.dumps(body),
        "attributes_json": json.dumps({"disposition": "consumed"}),
    }
    path.write_text(json.dumps(row) + "\n")
    assert audit._dispositions(path, "/owner/job", "execution") == [body]
    row["attributes_json"] = json.dumps({"disposition": "rejected"})
    path.write_text(json.dumps(row) + "\n")
    assert audit._dispositions(path, "/owner/job", "execution") == []
    with pytest.raises(ValueError, match="scope"):
        audit._dispositions(path, "/owner/job", "another-execution")


def test_task_parquet_loads_exact_task_and_detects_duplicate_ids(tmp_path):
    path = tmp_path / "tasks.parquet"
    spec = task("fixture", [("user", "Return 42")], "42")
    pq.write_table(pa.table({"task_spec": [spec.model_dump_json()]}), path)
    assert audit.read_tasks(path)["fixture"] == audit.Expected(
        "fixture", "marin-hierarchy", "42", (("user", "Return 42"),)
    )
    pq.write_table(pa.table({"task_spec": [spec.model_dump_json(), spec.model_dump_json()]}), path)
    with pytest.raises(ValueError, match="Duplicate task ID"):
        audit.read_tasks(path)


def test_visible_answer_only_after_grug_boundary():
    expected = audit.Expected("task", "arithmetic", "42")
    for text, reward, visible in [
        ("<|start_think|>41<|end_think|>42", 1.0, "42"),
        ("<|start_think|>42<|end_think|>41", 0.0, "41"),
        ("<|start_think|>42", 0.0, ""),
    ]:
        row = _record("generation", "uid", "group", 0, text, reward)
        decision = audit._first_answer(row, expected, materialize.VALIDATION_BUDGET)
        assert decision["visible"] == visible
        assert decision["reward_agrees_with_exact"]


def test_empty_length_failure_must_have_matching_zero_score_and_status():
    expected = audit.Expected("task", "arithmetic", "42")
    example = _record("generation", "uid", "group", 0, "", 0.0)
    (conversation,) = example.conversations
    (message,) = conversation.messages
    limited = message.generation.model_copy(update={"stop_reason": "length"})
    output = conversation.model_copy(update={"messages": [message.model_copy(update={"generation": limited})]})
    failed = example.attempt.grades[0].model_copy(update={"status": GradeStatus.SUBMISSION_FAILURE})
    attempt = example.attempt.model_copy(
        update={
            "stop_reason": "length",
            "grades": [failed],
            "outcome": RolloutOutcome(status="submission_failure", reward=0.0),
        }
    )
    result = audit._first_answer(RolloutRecord(attempt, (output,)), expected, materialize.VALIDATION_BUDGET)
    assert result["empty_length_failure"] and result["task_grade_agrees_with_exact"]
    assert not result["exact_and_normal_stop"]
    for grades in ([], [failed.model_copy(update={"score": 1.0})]):
        corrupt = attempt.model_copy(update={"grades": grades})
        bad = audit._first_answer(RolloutRecord(corrupt, (output,)), expected, materialize.VALIDATION_BUDGET)
        assert not bad["task_grade_agrees_with_exact"]


def test_a_normal_stop_can_be_an_empty_submission_but_never_a_success():
    expected = audit.Expected("task", "arithmetic", "42")
    blank = _record("generation", "u", "g", 0, "", 0.0)
    failed = blank.attempt.grades[0].model_copy(update={"status": GradeStatus.SUBMISSION_FAILURE})
    attempt = blank.attempt.model_copy(
        update={
            "stop_reason": "stop",
            "grades": [failed],
            "outcome": RolloutOutcome(status="submission_failure", reward=0.0),
        }
    )

    def check(record, events):
        return audit._first_answer(RolloutRecord(record, events), expected, materialize.VALIDATION_BUDGET)

    result = check(attempt, blank.conversations)
    assert result["empty_stop_failure"] and not result["empty_length_failure"]
    assert result["task_grade_agrees_with_exact"] and result["reward_agrees_with_exact"]
    assert not result["exact_and_normal_stop"]
    for change in [
        {"stop_reason": "length"},
        {"grades": []},
        {"grades": [failed.model_copy(update={"score": 1.0})]},
        {"outcome": RolloutOutcome(status="submission_failure", reward=1.0)},
    ]:
        assert not check(attempt.model_copy(update=change), blank.conversations)["task_grade_agrees_with_exact"]
    for answer in ("42", "other", "<think>unfinished"):
        supplied = _record("generation", "u", "g", 0, answer, 0.0)
        assert not check(attempt, supplied.conversations)["task_grade_agrees_with_exact"]


def test_matching_answer_on_last_token_counts_as_reward_but_misses_normal_stop(tmp_path):
    records = _fixture(tmp_path)
    tasks = {"task": audit.Expected("task", "arithmetic", "42")}
    events = [{"uid": "uid-a", "rollout_policy_step": 1, "batch_id": 1, "trajectory_count": 4, "response_tokens": 4}]
    first = next(row for row in records if row.attempt.rollout_id == "rollout-1")
    conversation = first.conversations[0]
    message = conversation.messages[0]
    assert message.generation is not None
    limited = message.generation.model_copy(update={"stop_reason": "length"})
    output = conversation.model_copy(update={"messages": [message.model_copy(update={"generation": limited})]})
    attempt = first.attempt.model_copy(update={"stop_reason": "length"})
    rows = [RolloutRecord(attempt, (output,)) if row is first else row for row in records]
    result = audit.analyze(
        rows,
        tasks,
        {"eval/": tasks},
        _metrics(),
        1,
        events,
        groups_per_update=1,
        training_budget=Budget(1, 1024, 1025),
        expected_eval={("eval/", 0)},
    )
    assert result["verified"], result["issues"]
    scores = result["first_answers"]["training"]
    assert scores["exact"] == 2 and scores["normal_stop_exact"] == 1
    assert scores["normal_stop_disagreements"] == scores["exact_at_limit"] == 1
    assert result["first_answers"]["disagreements"][0]["native_reward"] == 1.0
    early = audit.analyze(
        rows,
        tasks,
        {"eval/": tasks},
        _metrics(),
        1,
        events,
        groups_per_update=1,
        training_budget=Budget(2, 1024, 1026),
        expected_eval={("eval/", 0)},
    )
    assert not early["verified"]
    assert any("outside a verified exact answer" in issue for issue in early["issues"])


def test_longer_training_replies_leave_validation_cutoffs_unchanged(tmp_path):
    records = _fixture(tmp_path)
    tasks = {"task": audit.Expected("task", "arithmetic", "42")}
    events = [{"uid": "uid-a", "rollout_policy_step": 1, "batch_id": 1, "trajectory_count": 4, "response_tokens": 1028}]
    budget = materialize.ARMS["room"].training_budget

    def extend(row):
        conversation = row.conversations[0]
        message = conversation.messages[0]
        assert message.generation is not None
        generation = message.generation.model_copy(update={"response_token_ids": [3] * 1025})
        output = conversation.model_copy(update={"messages": [message.model_copy(update={"generation": generation})]})
        return RolloutRecord(row.attempt, (output,))

    rows = [extend(r) if r.attempt.rollout_id == "rollout-1" else r for r in records]
    validated = audit.analyze(
        rows,
        tasks,
        {"eval/": tasks},
        _metrics(),
        1,
        events,
        groups_per_update=1,
        expected_eval={("eval/", 0)},
        training_budget=budget,
    )
    assert validated["verified"], validated["issues"]
    invalid = [extend(r) if r.attempt.phase == "eval" else r for r in rows]
    report = audit.analyze(
        invalid,
        tasks,
        {"eval/": tasks},
        _metrics(),
        1,
        events,
        groups_per_update=1,
        expected_eval={("eval/", 0)},
        training_budget=budget,
    )
    assert not report["verified"]
    assert report["first_answers"]["evaluation"]["response_over_budget"] == 1
    decisions = audit.decisions(invalid, tasks, {"eval/": tasks}, events, training_budget=budget)
    assert [r["phase"] for r in decisions if r["response_over_budget"]] == ["eval"]
