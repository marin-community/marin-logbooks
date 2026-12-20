# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

from artifact_grades import REVERSE_SPEC, Grade, missing_facts
from repair import Dialogue
from rolloutengine.harness.user_proxy import UserModelResponse
from rolloutengine.models import ModelTurn
from rolloutengine.test_support import tool_call
from spec_interaction import PYTHON, START, Arm, SpecUser, Task, evaluate, opening_goal


def test_same_grader_and_private_brief_across_drafts():
    requests = []
    submissions = []

    class Backend:
        async def generate(self, request):
            requests.append(request.messages[-1]["content"])
            return UserModelResponse(
                [
                    "can you write a python function to reverse a string",
                    "lowercase please",
                    "with comments",
                    "add some comments",
                ][len(requests) - 1]
            )

    async def grader(answer):
        submissions.append(answer)
        return Grade("lower" in answer and "# reverse" in answer, {"private": "sentinel"})

    async def agent(request):
        if len(request.messages) == 2:
            assert "comments" not in str(request.messages) and "lowercase" not in str(request.messages)
            m = tool_call("ask_user", {"question": "what case?"}, call_id="one")
            return ModelTurn(m, (), (), None, "tool_calls")
        assert json.loads(request.messages[3]["content"])["reply"] == "lowercase please"
        text = "def reverse(x): return x[::-1].lower()"
        if request.messages[-1]["content"] == "add some comments":
            text = "# reverse first\n" + text
        return ModelTurn({"role": "assistant", "content": text}, (), (), None, "stop", text=text)

    user = SpecUser(Backend())
    task = Task("reverse", "Reverse in lowercase with comments", "Python", grader)
    opener = asyncio.run(user.message(task.specification, [], START))
    result = asyncio.run(evaluate(task, Arm.INTERACTIVE, opener, user, agent, retries=2, retry_control="redo"))
    assert result["live"]["grades"] == [False, True]
    assert result["generic"]["grades"] == [False, False, False]
    assert submissions[0] in requests[-2]
    assert "with comments" in requests[-1]
    assert all(task.specification in prompt and "sentinel" not in prompt for prompt in requests)
    assert "lowercase please" in requests[-1]
    assert "add some comments" not in str(result["generic"]["messages"])
    previous = {k: Dialogue(**v) for k, v in result.items()}
    extended = asyncio.run(
        evaluate(task, Arm.INTERACTIVE, opener, user, agent, retries=3, previous=previous, retry_control="redo")
    )
    assert extended["live"] == result["live"]
    assert extended["generic"]["grades"] == [False] * 4
    assert len(submissions) == 5


def test_private_preferences_are_unavailable_to_the_opening_writer():
    async def grade(answer):
        return Grade(False, {})

    task = Task("reverse", REVERSE_SPEC, PYTHON, grade)
    goal = opening_goal(task)
    assert "reverse a string" in goal and "lowercase" not in goal and "comment" not in goal


def test_equivalent_event_times():
    text = "Lantern Press Print Night June 12 Studio 4 Free"
    assert missing_facts(text + " 7:00 PM") == []
    assert missing_facts(text + " 19:00") == []
    assert missing_facts(text + " 7:30 pm") == ["7 pm"]


def test_unsure_or_repeated_feedback_does_not_trigger_another_submission():
    async def grade(text):
        return Grade(False, {})

    async def agent(request):
        text = "def reverse(x): return x[::-1]"
        return ModelTurn({"role": "assistant", "content": text}, (), (), None, "stop", text=text)

    for responses in (["unsure"], ["comments", "double-check?", "try again", "REVERSE PLEASE!"]):

        class Backend:
            samples = responses

            async def generate(self, request):
                return UserModelResponse(self.samples.pop(0))

        result = asyncio.run(
            evaluate(
                Task("reverse", REVERSE_SPEC, PYTHON, grade),
                Arm.DRAFT,
                "reverse please",
                SpecUser(Backend()),
                agent,
                retries=3,
            )
        )
        assert set(result) == {"live"}
        assert result["live"]["stop"] == "no_actionable_feedback"
        assert result["live"]["grades"] == [False]
        assert result["live"]["feedback"] == []
