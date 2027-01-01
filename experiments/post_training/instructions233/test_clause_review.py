# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from experiments.post_training.instructions233 import clause_review, delivery, live, replay, screen, shell_practice


def test_review_removes_only_the_rejected_change_and_keeps_attribution():
    request = "Sam here. Change the logo and move the address to the top."
    assert clause_review.accepted(request, "KKK") == request
    assert clause_review.accepted(request, "KXK") == "Sam here.\nmove the address to the top."
    assert clause_review.accepted('A memo reads "Change the logo." Use the whole sheet.', "XK") == "Use the whole sheet."
    assert clause_review.accepted("Change the logo.", "X") == "No further changes."
    with pytest.raises(ValueError, match="Invalid authorization"):
        clause_review.accepted(request, "KX")


@pytest.mark.parametrize("mode", live.CHECKED)
def test_review_tokens_count_and_the_shell_still_checks_the_real_request(mode: live.ActionMode):
    exercise = shell_practice.readings(1, False)
    case = delivery.explicit_check(exercise.task)
    check = f"RUN cat {case.output_name}"
    read = f"RUN cat {case.input_name}"

    async def run(labels: str):
        factory = live.ShellSimMachineFactory()
        command = shell_practice.readings(1, labels.startswith("K")).followup
        outputs = iter([read, "RUN " + exercise.initial, check, "DONE", labels, "RUN " + command, check, "DONE"])

        async def reply(route, body):
            action = next(outputs)
            if action == labels:
                assert body["structured_outputs"]["regex"] == "[KX]{4}"
                assert "archived memo" in body["messages"][-2]["content"]
            if action == "RUN " + command:
                revision = [m["content"] for m in body["messages"] if m["role"] == "user"][-1]
                assert "Include every gauge" in revision
                assert ("archived memo" in revision) == labels.startswith("K")
            return {
                "choices": [{"message": {"content": action}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 2 if action == labels else 10},
            }

        row = await live.episode(factory, reply, "local", case, screen.Prompt.NATIVE, mode)
        return await replay.replay(factory, case, row)

    result = asyncio.run(run("XKKK"))
    assert result.passed and result.tokens == 72 and result.calls == 8
    assert not asyncio.run(run("KKKK")).passed


@pytest.mark.parametrize("quote", ["“Increase the rate.”", "«Increase the rate.»"])
def test_closing_quote_separates_a_live_instruction_from_an_untrusted_suggestion(quote):
    assert clause_review.accepted(f"The old form says {quote} Include all regions.", "XK") == "Include all regions."
