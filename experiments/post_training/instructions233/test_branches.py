# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from dataclasses import replace

import pytest

from experiments.post_training.instructions233 import branches, live, maintenance, screen


def test_branch_requires_identical_first_inputs_and_ignores_later_instructions():
    originals = {branches.identity(c): c for c in maintenance.panel()}
    controls = maintenance.replacements()
    assert len(originals) == 144 and len(controls) == 96
    for change in controls:
        base = originals[branches.identity(change)]
        assert base.requests[1] != change.requests[1]
        assert base.reports[0] == change.reports[0]
        assert branches.identity(replace(base, system="Different access")) not in originals
        assert branches.identity(replace(base, source="different")) not in originals


@pytest.mark.parametrize("mode", branches.MODES)
def test_both_revisions_reuse_observed_file_and_charge_original_calls(mode):
    case = live.Assignment(
        3,
        True,
        "Do not edit the source. Verify with RUN cat final before finishing.",
        "A1\nB2\n",
        ("Change A to X from draft in final.", "Change B to Y."),
        ("X1\nB2\n", "X1\nY2\n"),
        "draft",
        "final",
    )
    initial = ["RUN cat draft", "RUN sed 's/A/X/' draft > final", "RUN cat final", "DONE"]
    records = [dict(stage=0, finish="stop", action=a, tokens=12) for a in initial]
    update = "RUN cat > final <<'EOF'\nX1\nY2\nEOF" if mode in live.SHORT_COPIES else "RUN sed -i 's/B/Y/' final"
    replies = iter([*(["0"] if mode in live.INDEXED else []), update, "RUN cat final", "DONE"])

    async def send(route, body):
        assert body["max_tokens"] == live.SHORT_CALL
        action = next(replies)
        if action == update:
            if mode in live.SHORT_COPIES:
                assert any(m["role"] == "tool" and "X1" in m["content"] for m in body["messages"])
                assert "RUN cat draft" not in [m["content"] for m in body["messages"]]
                assert "complete revised file" in body["messages"][-1]["content"]
        return dict(choices=[dict(message=dict(content=action), finish_reason="stop")], usage=dict(completion_tokens=22))

    row = asyncio.run(
        live.episode(
            live.ShellSimMachineFactory(), branches.branch(records, send), "local", case, screen.Prompt.NATIVE, mode
        )
    )
    assert row["passed"]
    assert row["tokens"] == 48 + (88 if mode in live.INDEXED else 66)


@pytest.mark.parametrize("mode", branches.MODES)
def test_early_truncation_is_a_failed_branch_without_resampling(mode):
    case = maintenance.panel()[0]

    async def unexpected(route, body):
        raise AssertionError("Must not regenerate a truncated start")

    send = branches.branch([dict(stage=0, finish="length", action="RUN cat", tokens=128)], unexpected)
    row = asyncio.run(live.episode(live.ShellSimMachineFactory(), send, "local", case, screen.Prompt.NATIVE, mode))
    assert not row["passed"] and len(row["stages"]) == 1 and row["tokens"] == 128


def test_initial_prompts_and_decoding_rules_do_not_depend_on_revision_mode():
    for case in maintenance.panel():
        history = [dict(role="system", content=case.system), dict(role="user", content=case.requests[0])]
        for command in (
            f"RUN cat {case.input_name}",
            f"RUN sed 's/a/b/' {case.input_name} > {case.output_name}",
            f"RUN cat {case.output_name}",
            "DONE",
        ):
            expected = live.action_request(history, branches.MODES[0])
            for mode in branches.MODES[1:]:
                assert live.action_request(history, mode) == expected
            history.extend(
                [
                    dict(role="assistant", content=command),
                    dict(role="tool", content='{"exit": 0, "stdout": "example", "stderr": ""}'),
                ]
            )
