# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Phase 3 Agentic Four Pi finish-notice budget and benchmark registry."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

LANE = Path(__file__).parent
if str(LANE) not in sys.path:
    sys.path.insert(0, str(LANE))

from evalrecords.rollout_attempts import Attempt, AttemptPhase  # noqa: E402
from phase3_agentic import (  # noqa: E402
    BENCHMARKS,
    PAPERBENCH_SNAPSHOT_CMD,
    _extract_sample_rewards,
    _merge_outcomes,
    _paperbench_snapshot_callback,
    _write_seal_once,
    build_repair_pro_config,
    build_run_config,
)
from phase3_agentic_pi import (  # noqa: E402
    CAP_MARK,
    RESPONSE_CAP_MARK,
    FinishNoticePolicy,
    StickyFinishBudget,
)
from rigging.filesystem.storage_path import StoragePath  # noqa: E402
from rolloutengine.models import ModelTurn, Prompt, TokenUsage  # noqa: E402
from shellbox.machine import Command, ExitReason, Result  # noqa: E402
from taskcompendium.grading_result import Outcome  # noqa: E402


def _prompt(user_text: str, max_tokens: int = 16_384) -> Prompt:
    return Prompt(
        messages=({"role": "user", "content": user_text},),
        options={"max_tokens": max_tokens},
    )


def test_sticky_context_warn_final_and_synthetic_stop():
    policy = FinishNoticePolicy(
        context_window=131_072,
        max_output_tokens=16_384,
        context_warn_remaining=24_000,
        context_reserve=17_000,
    )
    budget = StickyFinishBudget(policy=policy, model="test-model")

    # 1) Well within context: no notice, full 16,384 output cap.
    out, stop = budget.prepare(_prompt("solve it"), prompt_tokens=50_000)
    assert stop is None and out is not None
    assert "[Harness notice]" not in out.messages[0]["content"]
    assert out.options["max_tokens"] == 16_384

    # 2) Entering warn zone (21,000 remaining): warn notice attached and clamped to 21,000 - 17,000 = 4,000.
    p_warn = Prompt(
        messages=(
            {"role": "user", "content": "solve it"},
            {"role": "assistant", "content": "working"},
            {"role": "tool", "content": "tool out"},
        ),
        options={"max_tokens": 16_384},
    )
    out, stop = budget.prepare(p_warn, prompt_tokens=110_072)
    assert stop is None and out is not None
    assert "Start wrapping up" in out.messages[2]["content"]
    assert out.options["max_tokens"] == 4_000

    # 3) Next turn enters reserve zone (12,000 remaining): previous notice stays sticky on idx 2,
    #    and final notice attaches to new tool message idx 4.
    p_final = Prompt(
        messages=(
            *p_warn.messages,
            {"role": "assistant", "content": "almost done"},
            {"role": "tool", "content": "final check"},
        ),
        options={"max_tokens": 16_384},
    )
    out, stop = budget.prepare(p_final, prompt_tokens=119_072)
    assert stop is None and out is not None
    assert "Start wrapping up" in out.messages[2]["content"]
    assert "this is your final turn" in out.messages[4]["content"]
    assert out.options["max_tokens"] == 12_000 - 64

    # 4) Turn after final turn returns synthetic stop marker without calling the model.
    out, stop = budget.prepare(p_final, prompt_tokens=120_000)
    assert out is None and stop == CAP_MARK


def test_response_budget_binds_before_context_window():
    policy = FinishNoticePolicy(
        context_window=131_072,
        max_output_tokens=16_384,
        context_warn_remaining=24_000,
        context_reserve=17_000,
        response_warn_tokens=111_905,
        response_allowance_tokens=17_000,
        response_final_reserve=4_000,
    )
    budget = StickyFinishBudget(policy=policy, model="test-model")
    budget.record_turn(
        ModelTurn(
            message={"role": "assistant", "content": "x"},
            stop_reason="stop",
            prompt_token_ids=(),
            response_token_ids=(),
            logprobs=(),
            usage=TokenUsage(prompt_tokens=10_000, completion_tokens=112_000),
        )
    )
    out, stop = budget.prepare(_prompt("continue"), prompt_tokens=30_000)
    assert stop is None and out is not None
    assert "response budget remain" in out.messages[0]["content"]
    assert out.options["max_tokens"] <= 16_905 - 4_000

    budget.record_turn(
        ModelTurn(
            message={"role": "assistant", "content": "y"},
            stop_reason="stop",
            prompt_token_ids=(),
            response_token_ids=(),
            logprobs=(),
            usage=TokenUsage(prompt_tokens=30_000, completion_tokens=17_000),
        )
    )
    out, stop = budget.prepare(_prompt("done?"), prompt_tokens=35_000)
    assert out is None and stop == RESPONSE_CAP_MARK


def test_full_task_sets_registered():
    assert BENCHMARKS["tb21"].expected_tasks == 89
    assert BENCHMARKS["tb21"].trials == 5
    assert BENCHMARKS["swebench-pro"].expected_tasks == 642
    assert BENCHMARKS["swebench-pro"].trials == 1
    assert BENCHMARKS["swebench-science"].expected_tasks == 118
    assert BENCHMARKS["swebench-science"].trials == 4
    assert BENCHMARKS["paperbench"].expected_tasks == 20
    assert BENCHMARKS["paperbench"].trials == 3


def test_build_run_config_validates_daytona_declarative():
    dummy_model = SimpleNamespace(
        name="sftscale134-phase3-deepswe-nmax",
        identity="test-export-id",
        location="s3://marin-rno2a/test",
        tokenizer="marin-community/marin-tokenizer-tools",
        tokenizer_revision="3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09",
    )
    for bench in BENCHMARKS:
        cfg = build_run_config(bench, dummy_model)
        assert cfg.deployment.options[cfg.deployment.order[0]]["image_build"] == "declarative"
        assert cfg.task_machine is not None
        assert cfg.model.context_window == 131_072
    rep_cfg = build_repair_pro_config(dummy_model, ("tasks/row1.tar.gz:0", "tasks/row2.tar.gz:0"))
    assert rep_cfg.source_rows == ("tasks/row1.tar.gz:0", "tasks/row2.tar.gz:0")
    assert rep_cfg.task_machine is not None
    assert rep_cfg.task_machine.storage_mb == 10 * 1024


def test_paperbench_snapshot_callback_uses_machine_run(tmp_path: Path):
    seen_commands: list[Command] = []

    class FakeMachine:
        async def run(self, command: Command) -> Result:
            seen_commands.append(command)
            return Result(
                exit_code=0,
                stdout=b"",
                stderr=b"",
                stdout_truncated=False,
                stderr_truncated=False,
                reason=ExitReason.EXITED,
            )

        async def download_file(self, source: str, target: Path) -> None:
            assert source == "/logs/verifier/submission_dir.tar.gz"
            target.write_bytes(b"fake-tar-bytes")

    ctx = SimpleNamespace(
        machine=FakeMachine(),
        task=SimpleNamespace(id="task-0", labels={"paper_id": "paper-alpha"}),
        rollout_id="r-42",
    )
    callback = _paperbench_snapshot_callback(str(tmp_path))
    asyncio.run(callback(ctx))

    assert len(seen_commands) == 1
    assert seen_commands[0].argv == ("bash", "-lc", PAPERBENCH_SNAPSHOT_CMD)
    assert seen_commands[0].timeout == 300.0
    saved = tmp_path / "submissions" / "task-0__paper-alpha__r-42.tar.gz"
    assert saved.read_bytes() == b"fake-tar-bytes"

    # Verify StoragePath glob + sorting used by _grade_paperbench_async.
    sub_root = StoragePath(str(tmp_path)) / "submissions"
    found = sorted((sub_root / "*.tar.gz").glob(), key=str)
    assert [p.name for p in found] == ["task-0__paper-alpha__r-42.tar.gz"]
    (StoragePath(str(tmp_path)) / "summary.json").write_text("{}\n")
    assert (tmp_path / "summary.json").read_text() == "{}\n"


def test_extract_sample_rewards_parses_finestore_samples_schema():
    rows = [
        {
            "doc_id": "swe-sci-001",
            "trial_id": "abc123/0/1",
            "grading": {"method": "taskcompendium:script", "metric": "reward", "score": 1.0},
        },
        {
            "doc_id": "swe-sci-001",
            "trial_id": "abc123/1/0",
            "grading": {"method": "taskcompendium:script", "metric": "reward", "score": 0.0},
        },
        {
            "doc_id": "swe-sci-002",
            "trial_id": "def456/0/0",
            "grading": {"method": "taskcompendium:script", "metric": "reward", "score": None},
        },
    ]
    by_attempt, by_trial = _extract_sample_rewards(rows)
    assert by_attempt == {("swe-sci-001", 0, 1): 1.0, ("swe-sci-001", 1, 0): 0.0}
    assert by_trial == {("swe-sci-001", 0): 1.0, ("swe-sci-001", 1): 0.0}


def test_write_seal_once_uses_conditional_object_write(tmp_path: Path):
    seal_path = StoragePath(str(tmp_path)) / "seal.json"
    summary = {"benchmark": "tb21", "mean_pass_at_1": 0.125, "sealed": True}
    assert _write_seal_once(seal_path, summary) is True
    assert _write_seal_once(seal_path, {"benchmark": "tb21", "mean_pass_at_1": 0.999}) is False
    assert '"mean_pass_at_1": 0.125' in (tmp_path / "seal.json").read_text()


def test_merge_outcomes_preserves_valid_and_replaces_infra():
    def _att(dataset: str, task_id: str, source_row: str, outcome: Outcome, retry: int = 0) -> Attempt:
        return Attempt(
            dataset=dataset,
            task_id=task_id,
            source_row=source_row,
            trial=0,
            retry=retry,
            phase=AttemptPhase.FINISHED,
            seed=0,
            outcome=outcome,
            error=None,
            result_blob=None,
            prompt_tokens=None,
            completion_tokens=None,
        )

    valid_orig = _att("orig", "t1", "row1:0", Outcome.GRADED)
    infra_orig = _att("orig", "t2", "row2:0", Outcome.INFRA_ERROR, retry=4)
    repaired_row2 = _att("repaired", "t2-new", "row2:0", Outcome.GRADED)
    repaired_row1 = _att("repaired", "t1-new", "row1:0", Outcome.GRADED)
    merged, n_rep = _merge_outcomes(
        {("row1:0", 0): (valid_orig, 1.0), ("row2:0", 0): (infra_orig, None)},
        {("row1:0", 0): (repaired_row1, 0.0), ("row2:0", 0): (repaired_row2, 1.0)},
    )
    assert n_rep == 1
    assert merged[("row1:0", 0)] == (valid_orig, 1.0)
    assert merged[("row2:0", 0)] == (repaired_row2, 1.0)
