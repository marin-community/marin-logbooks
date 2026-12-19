# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from taskcompendium.models import EnvironmentRequirements
from taskcompendium.user_proxy import (
    ASK_USER_TOOL,
    USER_PROXY_ACTION_INTERFACE,
    HiddenFact,
    UserBrief,
    UserPersona,
    UserProxyState,
    user_proxy_requirement,
)

from rolloutengine.harness.shell import ShellHarness, task_prompt
from rolloutengine.harness.user_proxy import (
    BUDGET_EXHAUSTED_REPLY,
    CONVERSATION_ENDED_REPLY,
    END_CONVERSATION_TOKEN,
    OpenAIUserModelConfig,
    UserModelFormat,
    UserModelRequest,
    UserModelResponse,
    UserProxyProvider,
    strip_reasoning_and_control_tokens,
)
from rolloutengine.test_support import (
    SHELL,
    ReplayModel,
    arithmetic_task,
    engine,
    rollout_spec,
    tool_call,
    tool_observations,
)


class RecordingUserBackend:
    """In-memory backend that records wire messages and replays scripted user replies."""

    def __init__(self, replies: list[UserModelResponse]):
        self.replies = list(replies)
        self.requests: list[UserModelRequest] = []
        self.closed = False

    async def generate(self, request: UserModelRequest) -> UserModelResponse:
        self.requests.append(request)
        return self.replies.pop(0)

    async def close(self) -> None:
        self.closed = True


def _sample_state(*, max_questions: int = 2, persona: UserPersona = UserPersona.TERSE) -> UserProxyState:
    return UserProxyState(
        brief=UserBrief(
            task_intent="Compute the sum and format it cleanly.",
            opening_prompt="What is 7 + 5?",
            hidden_facts=(
                HiddenFact(
                    key="delivery_format",
                    category="delivery_format",
                    statement="Reply with just the bare integer.",
                    disclosure_topics=("format",),
                ),
            ),
        ),
        persona=persona,
        max_questions=max_questions,
    )


def _interactive_task(state: UserProxyState):
    return arithmetic_task(
        environment_requirements=EnvironmentRequirements(tool_providers={"user": user_proxy_requirement(state)}),
        interaction_tools=(ASK_USER_TOOL,),
    )


async def test_user_proxy_enforces_question_budget_and_tracks_history():
    backend = RecordingUserBackend(
        [
            UserModelResponse(text="Just the integer."),
            UserModelResponse(text="No extra words."),
        ]
    )
    provider = UserProxyProvider(backend, model_format=UserModelFormat.ROLEPLAY_CHAT)
    harnesses = {SHELL: ShellHarness(command_timeout=None, tools={USER_PROXY_ACTION_INTERFACE: provider})}
    task = _interactive_task(_sample_state(max_questions=2))
    model = ReplayModel(
        [
            tool_call(ASK_USER_TOOL.name, {"question": "What format do you want?"}, call_id="q1"),
            tool_call(ASK_USER_TOOL.name, {"question": "Should I include prose?"}, call_id="q2"),
            tool_call(ASK_USER_TOOL.name, {"question": "Anything else?"}, call_id="q3"),
            {"role": "assistant", "content": "12"},
        ]
    )

    graded = await engine(model, harnesses=harnesses).run_task(rollout_spec(task, max_turns=5))

    observations = tool_observations(graded)
    assert observations[0] == {"reply": "Just the integer.", "remaining_questions": 1, "conversation_ended": False}
    assert observations[1] == {"reply": "No extra words.", "remaining_questions": 0, "conversation_ended": False}
    assert observations[2] == {
        "reply": BUDGET_EXHAUSTED_REPLY,
        "remaining_questions": 0,
        "budget_exhausted": True,
    }
    assert len(backend.requests) == 2
    assert [m["role"] for m in backend.requests[1].messages] == ["system", "user", "assistant", "user"]
    assert backend.requests[1].messages[1]["content"] == "What format do you want?"
    assert backend.requests[1].messages[2]["content"] == "Just the integer."
    assert backend.requests[1].messages[3]["content"] == "Should I include prose?"
    assert graded.grade.reward == 1.0


async def test_flipped_userlm_message_roles_and_endconversation_handling():
    backend = RecordingUserBackend(
        [
            UserModelResponse(text="Just the number please.", ended_conversation=True),
        ]
    )
    provider = UserProxyProvider(backend, model_format=UserModelFormat.FLIPPED_USERLM)
    harnesses = {SHELL: ShellHarness(command_timeout=None, tools={USER_PROXY_ACTION_INTERFACE: provider})}
    task = _interactive_task(_sample_state(max_questions=4))
    model = ReplayModel(
        [
            tool_call(ASK_USER_TOOL.name, {"question": "Any format preference?"}, call_id="q1"),
            tool_call(ASK_USER_TOOL.name, {"question": "Follow-up after end?"}, call_id="q2"),
            {"role": "assistant", "content": "12"},
        ]
    )

    graded = await engine(model, harnesses=harnesses).run_task(rollout_spec(task, max_turns=4))

    assert len(backend.requests) == 1
    wire = backend.requests[0].messages
    assert [m["role"] for m in wire] == ["system", "user", "assistant"]
    assert wire[1]["content"] == "What is 7 + 5?"
    assert wire[2]["content"] == "Any format preference?"
    observations = tool_observations(graded)
    assert observations[0] == {"reply": "Just the number please.", "remaining_questions": 0, "conversation_ended": True}
    assert observations[1] == {
        "reply": CONVERSATION_ENDED_REPLY,
        "remaining_questions": 0,
        "conversation_ended": True,
    }
    assert graded.grade.reward == 1.0


async def test_user_proxy_reports_bad_arguments_as_observations():
    backend = RecordingUserBackend([])
    provider = UserProxyProvider(backend)
    harnesses = {SHELL: ShellHarness(command_timeout=None, tools={USER_PROXY_ACTION_INTERFACE: provider})}
    task = _interactive_task(_sample_state())
    model = ReplayModel(
        [
            tool_call(ASK_USER_TOOL.name, {"prompt": "wrong key"}, call_id="bad_key"),
            tool_call(ASK_USER_TOOL.name, {"question": "   "}, call_id="empty"),
            {"role": "assistant", "content": "12"},
        ]
    )

    graded = await engine(model, harnesses=harnesses).run_task(rollout_spec(task, max_turns=4))

    observations = tool_observations(graded)
    assert "error" in observations[0]
    assert "error" in observations[1]
    assert backend.requests == []
    assert graded.grade.reward == 1.0


async def test_openai_user_backend_strips_think_blocks_and_end_token_over_http():
    captured_payloads: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_payloads.append(body)
            response = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": (
                                f"<think>Do not leak hidden facts.</think>Bare integer only.{END_CONVERSATION_TOKEN}"
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
            }
            payload = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    provider = UserProxyProvider.from_openai_config(
        OpenAIUserModelConfig(
            base_url=f"http://{host}:{port}/v1",
            model="test-userlm",
            format=UserModelFormat.FLIPPED_USERLM,
            temperature=0.0,
            max_tokens=64,
        )
    )
    try:
        harnesses = {SHELL: ShellHarness(command_timeout=None, tools={USER_PROXY_ACTION_INTERFACE: provider})}
        task = _interactive_task(_sample_state())
        model = ReplayModel(
            [
                tool_call(ASK_USER_TOOL.name, {"question": "What format should I use?"}, call_id="q1"),
                {"role": "assistant", "content": "12"},
            ]
        )
        graded = await engine(model, harnesses=harnesses).run_task(rollout_spec(task, max_turns=3))
    finally:
        await provider.close()
        server.shutdown()
        server.server_close()

    assert len(captured_payloads) == 1
    assert captured_payloads[0]["model"] == "test-userlm"
    assert tool_observations(graded) == [
        {"reply": "Bare integer only.", "remaining_questions": 0, "conversation_ended": True}
    ]
    assert graded.grade.reward == 1.0


def test_task_prompt_advertises_ask_user_without_leaking_hidden_brief():
    task = _interactive_task(_sample_state())
    prompt = task_prompt(task, None, (ASK_USER_TOOL,))
    serialized = json.dumps({"messages": prompt.messages, "options": prompt.options})
    assert "ask_user" in serialized
    assert "Reply with just the bare integer." not in serialized
    assert "Compute the sum and format it cleanly." not in serialized


def test_strip_reasoning_handles_unclosed_think_block():
    cleaned, ended = strip_reasoning_and_control_tokens("Sure.<think>private hidden requirement leak")
    assert cleaned == "Sure."
    assert ended is False
