# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

from casual_requests import cases
from repair import User, conversation
from rolloutengine.harness.user_proxy import UserModelFormat, UserModelResponse
from rolloutengine.models import ModelTurn
from rolloutengine.test_support import tool_call


def test_repair_keeps_the_question_history_and_forks_only_at_failure():
    case = cases()[0]
    correct, wrong, *_ = case.names
    requests = []

    class Simulator:
        async def generate(self, request):
            requests.append(request.messages)
            return UserModelResponse("android" if len(requests) == 1 else "oh, stable please")

    async def agent(request):
        last = request.messages[-1]
        if len(request.messages) == 2:
            message = tool_call("ask_user", {"question": "which phone?"}, call_id="phone")
        else:
            if last["role"] == "tool":
                assert json.loads(last["content"])["reply"] == "android"
            text = correct if last["content"] == "oh, stable please" else wrong
            message = {"role": "assistant", "content": text}
        return ModelTurn(message, (), (), None, "stop", text=message.get("content", ""))

    branches = asyncio.run(
        conversation(case, agent, User(Simulator(), UserModelFormat.ROLEPLAY_CHAT), retry_control="redo")
    )
    live, control = branches["live"], branches["generic"]
    assert live.grades == [False, True]
    assert control.grades == [False, False, False]
    assert control.feedback == ["redo", "redo"]
    assert live.messages[:5] == control.messages[:5]
    assert len(requests) == 2
    transcript = json.loads(requests[1][-1]["content"].splitlines()[1])
    assert transcript[1:] == [{"assistant": "which phone?"}, {"human": "android"}, {"assistant": wrong}]
    assert correct not in str(requests)
    assert "oh, stable please" not in str(control.messages)


def test_simulator_cannot_name_the_solution_even_when_it_can_infer_it():
    case = cases()[0]
    correct, wrong, *_ = case.names

    class Simulator:
        async def generate(self, request):
            return UserModelResponse(f"pick {correct.lower()}!")

    async def agent(request):
        text = wrong if len(request.messages) == 2 else correct
        return ModelTurn({"role": "assistant", "content": text}, (), (), None, "stop", text=text)

    branches = asyncio.run(conversation(case, agent, User(Simulator(), UserModelFormat.ROLEPLAY_CHAT)))
    assert set(branches) == {"live"}
    assert branches["live"].feedback == []
    assert branches["live"].stop == "no_actionable_feedback"
    assert branches["live"].grades == [False]
    assert not case.passes(f"{wrong} or {correct}")
