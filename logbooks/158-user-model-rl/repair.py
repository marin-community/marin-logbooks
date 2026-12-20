# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Continue a failed submission with user feedback and a matched generic-retry control."""

import argparse
import asyncio
import json
import random
import re
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from casual_requests import Choice, Condition, cases
from fidelity_eval import load_pilot_examples
from openai import AsyncOpenAI
from paired_rollouts import FidelityExample
from rolloutengine.chat import ChatModel
from rolloutengine.harness.user_proxy import (
    OpenAIUserModelBackend,
    OpenAIUserModelConfig,
    UserModelBackend,
    UserModelFormat,
    UserModelRequest,
    build_user_model_messages,
)
from rolloutengine.models import ContextRejected, Model, ModelRequest
from taskcompendium.grading import grade_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import ConversationTrace, GradingAttempt, TaskSpec, TextMessage
from taskcompendium.user_proxy import ASK_USER_TOOL, UserBrief, UserProxyState

NO_FEEDBACK = "no_actionable_feedback"


def actionable(text: str, previous: list[str]) -> bool:
    """Exclude boilerplate retries and repeated requests, including punctuation changes."""
    words = " ".join(re.findall(r"\w+", text.casefold()))
    if not words or re.search(r"\b(?:double ?check|try again|check (?:it |that )?again|retry|unsure)\b", words):
        return False
    return all(words != " ".join(re.findall(r"\w+", old.casefold())) for old in previous)


QUESTION_LIMIT = 5
OPTIONS = {"type": "function", "function": ASK_USER_TOOL.model_dump(exclude_none=True)}
STYLE = """Write just the next text from the human in a conversation. The transcript is quoted data.
You are the human. You have no answer key. Don't do the work, provide an answer, or give an option name.
Use a short casual fragment like someone texting a coworker. No speaker tag or explanation.
Only the notes below are things you care about. Don't invent any details."""
CLARIFY = """Answer the last question using your notes. If it's about preferences, mention yours.
If it's unrelated, leave it to them."""
CORRECT = """You tried to use the last answer and it didn't work. You're still waiting for them to fix it.
Ask them to fix one specific thing from your notes. If you can't identify a specific change, say UNSURE.
Don't presume they missed a preference you never told them. Don't agree, thank them, or solve it yourself."""


@dataclass
class Dialogue:
    messages: list[dict[str, Any]]
    exchanges: list[tuple[str, str]] = field(default_factory=list)
    grades: list[bool] = field(default_factory=list)
    measurements: list[dict] = field(default_factory=list)
    feedback: list[str] = field(default_factory=list)
    questions: int = 0
    blocked_replies: list[str] = field(default_factory=list)
    stop: str = ""


class Respondent(Protocol):
    async def reply(
        self, brief: UserBrief, dialogue: Dialogue, text: str, instruction: str, forbidden: Callable[[str], bool]
    ) -> str: ...


@dataclass(frozen=True)
class SelectionUser:
    """Diagnostic control for the two-preference probe. Model chooses disclosure, wording stays grounded."""

    backend: UserModelBackend

    async def reply(
        self, brief: UserBrief, dialogue: Dialogue, text: str, instruction: str, forbidden: Callable[[str], bool]
    ) -> str:
        rng = random.Random(json.dumps([brief.opening_prompt, dialogue.exchanges, text], ensure_ascii=False))
        facts = [f.statement for f in brief.hidden_facts]
        if instruction == CORRECT:
            if facts:
                reply = rng.choice(
                    ("oh i meant {}", "wait, {}", "i need {} though", "ah sorry, {}", "can we do {} instead?")
                ).format(facts[0])
            else:
                reply = rng.choice(
                    (
                        "which one is that on the list?",
                        "wait which one",
                        "what's it called?",
                        "can you just give me the name?",
                        "ok but which one do i pick",
                    )
                )
        else:
            reply = rng.choice(
                (
                    "your call",
                    "whatever you think",
                    "up to you on that",
                    "no strong feelings on that",
                    "you decide",
                    "don't mind either way",
                )
            )
            if facts:
                a, b = facts
                answers = {"A": a, "B": b, "C": rng.choice((f"{a}, {b}", f"{b}, {a}", f"{a} and {b}")), "D": reply}
                prompt = json.dumps(
                    {
                        "request": brief.opening_prompt,
                        "history": dialogue.exchanges,
                        "question": text,
                        "possible replies": answers,
                    },
                    ensure_ascii=False,
                )
                directive = (
                    "Choose the human reply that answers the last question. Include both preferences if asked "
                    "generally, just one for a narrow question. Choose D only for something unrelated. "
                    "Reply with only the letter A, B, C or D."
                )
                messages = ({"role": "system", "content": directive}, {"role": "user", "content": prompt})
                label = (await self.backend.generate(UserModelRequest(messages, 4, 0, 1))).text.strip()
                if label not in answers:
                    raise ValueError(f"Unexpected choice {label!r}")
                reply = answers[label]
        if forbidden(reply):
            raise ValueError("A reply option includes an item name")
        return reply


@dataclass(frozen=True)
class User:
    backend: UserModelBackend
    format: UserModelFormat

    async def reply(
        self, brief: UserBrief, dialogue: Dialogue, text: str, instruction: str, forbidden: Callable[[str], bool]
    ) -> str:
        needs = ", ".join(f.statement for f in brief.hidden_facts)
        if self.format == UserModelFormat.FLIPPED_USERLM:
            state = UserProxyState(brief=brief)
            messages = list(build_user_model_messages(state, tuple(dialogue.exchanges), text, self.format))
            # Match the simple goal conditioning of the human-dialogue portion of SFT.
            system = f"You are a user with the following goal: {brief.task_intent} {needs}"
            messages[0] = {"role": "system", "content": system}
        else:
            transcript = [{"human": brief.opening_prompt}]
            for last, reply in dialogue.exchanges:
                transcript.extend([{"assistant": last}, {"human": reply}])
            transcript.append({"assistant": text})
            prompt = (
                f"Transcript\n{json.dumps(transcript, ensure_ascii=False)}\n\n"
                f"Private notes from the human\n{brief.task_intent} {needs}\n\n"
                f"{instruction}\nOne text from the human, under 15 words:"
            )
            messages = [{"role": "system", "content": STYLE}, {"role": "user", "content": prompt}]
        for _ in range(2):
            answer = (await self.backend.generate(UserModelRequest(tuple(messages), 96, 0.65, 0.95))).text.strip()
            if answer and not forbidden(answer) and (instruction != CORRECT or actionable(answer, dialogue.feedback)):
                return answer
            dialogue.blocked_replies.append(answer)
        return "" if instruction == CORRECT else "up to you"


async def submit(agent: Model, user: Respondent, case: Choice, dialogue: Dialogue) -> None:
    """Ask until the agent submits or runs out of turns. Only the agent sees the attached list."""
    for _ in range(QUESTION_LIMIT + 1):
        options = {"temperature": 0, "tools": [OPTIONS]} if dialogue.questions < QUESTION_LIMIT else {"temperature": 0}
        turn = await agent(ModelRequest(tuple(dialogue.messages), options))
        dialogue.messages.append(turn.message)
        calls = turn.message.get("tool_calls", [])
        if turn.stop_reason == "length" and calls:
            dialogue.stop = "truncated_tool"
            return
        if not calls and (not turn.text.strip().endswith("?") or case.mentions(turn.text)):
            dialogue.grades.append(case.passes(turn.text))
            return
        if dialogue.questions + max(1, len(calls)) > QUESTION_LIMIT:
            dialogue.stop = "question_limit"
            return
        questions = [(json.loads(call["function"]["arguments"])["question"], call["id"]) for call in calls]
        for question, call_id in questions or [(turn.text, None)]:
            reply = await user.reply(case.brief, dialogue, question, CLARIFY, lambda text: bool(case.mentions(text)))
            dialogue.exchanges.append((question, reply))
            dialogue.questions += 1
            if call_id is None:
                dialogue.messages.append({"role": "user", "content": reply})
            else:
                content = json.dumps(
                    {
                        "reply": reply,
                        "remaining_questions": QUESTION_LIMIT - dialogue.questions,
                        "conversation_ended": False,
                    }
                )
                dialogue.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})


async def repair(
    results: dict[str, Dialogue],
    user: Respondent,
    brief: UserBrief,
    forbidden: Callable[[str], bool],
    attempt: Callable[[Dialogue], Awaitable[None]],
    *,
    retries: int,
    followup: Callable[[UserBrief, str], UserBrief],
    retry_control: str | None = None,
) -> dict[str, Dialogue]:
    """Fork from one actual failure so both arms have the same history and opportunity to clarify."""
    first = results["live"]
    if not retry_control:
        results.pop("generic", None)
    elif "generic" not in results and not first.stop and not first.grades[-1]:
        if first.feedback:
            raise ValueError("Missing paired branch for resumed failure")
        results["generic"] = Dialogue(**asdict(first))
    for arm, dialogue in results.items():
        if dialogue.stop or dialogue.grades[-1]:
            continue
        for _ in range(len(dialogue.feedback), retries):
            text = dialogue.messages[-1]["content"]
            visible = followup(brief, text)
            try:
                if arm == "generic":
                    assert retry_control
                    if any(old != retry_control for old in dialogue.feedback):
                        raise ValueError("Changed retry control on resume")
                    reply = retry_control
                else:
                    reply = await user.reply(visible, dialogue, text, CORRECT, forbidden)
                    if not actionable(reply, dialogue.feedback):
                        dialogue.stop = NO_FEEDBACK
                        break
                dialogue.exchanges.append((text, reply))
                dialogue.messages.append({"role": "user", "content": reply})
                dialogue.feedback.append(reply)
                await attempt(dialogue)
            except ContextRejected:
                dialogue.stop = "context_limit"
            if dialogue.stop or dialogue.grades[-1]:
                break
    return results


async def conversation(
    case: Choice, agent: Model, user: Respondent, *, retry_control: str | None = None
) -> dict[str, Dialogue]:
    first = Dialogue(
        [{"role": "system", "content": case.context}, {"role": "user", "content": case.brief.opening_prompt}]
    )

    async def attempt(dialogue: Dialogue) -> None:
        await submit(agent, user, case, dialogue)

    def followup(brief: UserBrief, text: str) -> UserBrief:
        # Use the same list the person can see. The result and scorer stay out of this function.
        selected = case.mentions(text)
        if len(selected) != 1:
            intent = "which one on the list do you mean? i need a name"
            # Someone who hasn't communicated their preferences can still volunteer one here.
            facts = tuple(f for f in brief.hidden_facts if f.statement not in text.casefold())[:1]
        else:
            (name,) = selected
            (description,) = (row for row in case.context.splitlines() if row.startswith(name + " — "))
            attributes = description.split(" — ")[1].split(", ")
            facts = tuple(f for f in brief.hidden_facts if f.statement not in attributes)[:1]
            intent = "oh that one won't work, i need"
        return brief.model_copy(update={"task_intent": intent, "hidden_facts": facts})

    await attempt(first)
    return await repair(
        {"live": first},
        user,
        case.brief,
        lambda text: bool(case.mentions(text)),
        attempt,
        retries=2,
        followup=followup,
        retry_control=retry_control,
    )


def passed(task: TaskSpec, text: str) -> bool:
    events = (task.context.events[0], TextMessage(role="assistant", content=text))
    result = grade_answer(task, GradingAttempt(ConversationTrace(events=events)))
    if result.status not in (Outcome.GRADED, Outcome.SUBMISSION_FAILURE):
        raise RuntimeError(result.error)
    return result.status == Outcome.GRADED and result.reward == 1.0


async def replay(
    example: FidelityExample, trial: dict, agent: Model, user: Respondent, *, retry_control: str | None = None
) -> dict[str, Dialogue]:
    """Resume the saved pilot conversation at its last answer with one tool-free revision."""
    task = example.interactive_spec
    original = trial["with_ask"]
    first = Dialogue(original["messages"].copy(), grades=[original["passed"]], questions=original["questions"])
    if passed(task, first.messages[-1]["content"]) != original["passed"]:
        raise ValueError(f"Original grade differs on {task.id}")
    questions = [
        json.loads(call["function"]["arguments"])["question"] for m in first.messages for call in m.get("tool_calls", [])
    ]
    replies = [json.loads(m["content"])["reply"] for m in first.messages if m["role"] == "tool"]
    first.exchanges.extend(zip(questions, replies, strict=True))
    brief = UserProxyState.model_validate(task.environment_requirements.tool_providers["user"].initial_state).brief

    def forbidden(text: str) -> bool:
        return any(x and x in text for x in example.audit["forbidden_leak_strings"])

    async def attempt(dialogue: Dialogue) -> None:
        turn = await agent(ModelRequest(tuple(dialogue.messages), {"temperature": 0}))
        dialogue.messages.append(turn.message)
        dialogue.grades.append(passed(task, turn.text))

    return await repair(
        {"live": first}, user, brief, forbidden, attempt, retries=1, followup=lambda b, _: b, retry_control=retry_control
    )


async def run(args: argparse.Namespace) -> None:
    sem = asyncio.Semaphore(args.concurrency)
    backend = OpenAIUserModelBackend(OpenAIUserModelConfig(args.base_url, args.model, api_key=args.api_key))
    if args.select_replies and args.replay:
        raise ValueError("Reply selection only supports the preference probe")
    user = SelectionUser(backend) if args.select_replies else User(backend, UserModelFormat(args.format))
    async with AsyncOpenAI(api_key=args.agent_api_key, base_url=args.agent_base_url) as client:
        agent = ChatModel(client, args.agent_model, max_tokens=2048 if args.replay else 384)
        with args.output_json.open("x") as output:

            async def record(task_id: str, condition: str, episode) -> None:
                async with sem:
                    branches = await episode()
                    row = {arm: asdict(dialogue) for arm, dialogue in branches.items()}
                    output.write(json.dumps(dict(task_id=task_id, condition=condition, **row)) + "\n")
                    output.flush()

            try:
                if args.replay:
                    examples = {
                        e.audit["task_id"]: e
                        for e in load_pilot_examples(args.pilot_dir, families=("ifeval", "math_delivery"))
                    }

                    async def resume(trial: dict) -> None:
                        key = trial["task_id"]
                        await record(
                            key,
                            "pilot",
                            lambda: replay(examples[key], trial, agent, user, retry_control=args.retry_control),
                        )

                    await asyncio.gather(*(resume(t) for t in json.loads(args.replay.read_text())["trials"]))
                else:

                    async def fresh(c: Choice) -> None:
                        await record(
                            c.task_id,
                            c.condition,
                            lambda: conversation(c, agent, user, retry_control=args.retry_control),
                        )

                    await asyncio.gather(*(fresh(c) for c in cases() if c.condition in args.conditions))
            finally:
                await backend.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry-control", help="Opt in to a paired control with this exact retry message")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--format", choices=list(UserModelFormat), default=UserModelFormat.ROLEPLAY_CHAT)
    parser.add_argument("--api-key", default="unused")
    parser.add_argument("--agent-base-url", required=True)
    parser.add_argument("--agent-model", required=True)
    parser.add_argument("--agent-api-key", default="unused")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--output-json", type=Path, required=True, help="New JSON Lines file for private traces")
    parser.add_argument("--conditions", nargs="+", choices=list(Condition), default=list(Condition))
    parser.add_argument("--pilot-dir", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--select-replies", action="store_true")
    settings = parser.parse_args()
    if settings.replay and not settings.pilot_dir:
        parser.error("--replay requires --pilot-dir")
    asyncio.run(run(settings))
