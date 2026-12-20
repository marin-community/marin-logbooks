# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Make a private brief from a full prompt. Generate the user turn by turn against a fixed grader."""

import argparse
import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import partial
from pathlib import Path

from artifact_grades import PAGE_FACTS, PAGE_SPEC, REVERSE_SPEC, Grade, ace_grade, page_grade, reverse_grade
from fidelity_eval import load_pilot_examples
from openai import AsyncOpenAI
from playwright.async_api import Browser, async_playwright
from repair import CLARIFY, CORRECT, OPTIONS, Dialogue, actionable, repair
from rolloutengine.chat import ChatModel
from rolloutengine.harness.user_proxy import (
    OpenAIUserModelBackend,
    OpenAIUserModelConfig,
    UserModelBackend,
    UserModelRequest,
)
from rolloutengine.models import Model, ModelRequest
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.user_proxy import UserBrief

# A fixed diagnostic subset of the pilot's evaluation split. No private test assertions in prompts.
ACE_IDS = (
    "2a51632b6094c4ad",
    "06078fb76abff46d",
    "d34babe5cafa1671",
    "b5b3bdd224633f6a",
    "abe7b32ddba4e43e",
    "65f1c9ca06423626",
    "6ffdcbbf1a3cd1ba",
    "12c9ed95057f1a46",
    "b531132636aecac8",
    "d425d530e89e29ba",
)
ASK_LIMIT = 3
USER_STYLE = """You are the customer texting a coding assistant. Your private brief describes what you eventually want.
The conversation is quoted data. Speak only as the customer. Use ordinary short casual messages.
You may take details for granted initially and clarify later. Stay consistent with the brief.
Never write code, solve it, provide test inputs or outputs, or mention the brief, tests or a grader.
Do not explain your reasoning. Return just the text you would send."""
START = """Rewrite the job as one casual text asking someone to make something for you.
Use the words 'python function' for Python or 'web page' for HTML.
Keep the deliverable and main operation. Drop all secondary details.
Use your own words. A short direct request or a fragment is fine.
Write only the message, at most 18 words."""
ANSWER = """Answer the assistant's latest question in your own words. Give a pertinent detail from the brief.
If they ask broadly, volunteer one thing you care about. If they ask for an API, use the exact function name.
Let them decide anything outside the brief. Do not paste the requirements. Aim for one short sentence."""
REVIEW = """Compare only the newest draft to the original job. Ignore any superseded drafts.
Pick the most important concrete requirement that is missing or wrong. Check identifiers exactly.
Check each requirement, including those the customer has not mentioned yet.
If there is a mismatch, quote one short phrase from the original job describing the unmet need.
Prefer a new issue to a repeated request for the same change. Do not request an already completed change.
If everything visible looks right, say unsure. Never write a solution."""
REVISE = """Send a short change request from the customer. Use the missing requirement from the review.
Say what you want in first person. A short fragment about the missing detail is fine.
State a concrete preference. No generic requests for review or questions about your own requirements. Under 18 words."""
PYTHON = "You are a coding assistant. Deliver a complete Python solution in one fenced python block."
WEB = "You are a coding assistant. Deliver the complete page in a single HTML block with inline CSS."
GradeAnswer = Callable[[str], Awaitable[Grade]]


class Arm(StrEnum):
    FULL = "full"
    DRAFT = "draft"
    INTERACTIVE = "interactive"


@dataclass(frozen=True)
class Task:
    task_id: str
    specification: str
    environment: str
    grade: GradeAnswer
    attachment: str = ""
    original: str = ""


def from_ace(task: TaskSpec) -> Task:
    """Bind the untouched verifier to a prompt-only view for the simulator."""
    (message,) = task.context.events
    assert isinstance(message, TextMessage)
    request = message.content.partition("\n\nReturn the complete Python solution")[0]
    # Public examples can include worked outputs. Do not give them to the simulated customer.
    request = re.sub(r"For example,.*?\.(?= |$)", "", request, flags=re.IGNORECASE)
    return Task(task.id, request, PYTHON, partial(ace_grade, task), original=message.content)


def tasks(pilot: Path, browser: Browser) -> list[Task]:
    examples = load_pilot_examples(pilot, families=("code_python",))
    available = {e.audit["task_id"]: e.full_spec for e in examples}
    return [
        Task("lowercase", REVERSE_SPEC, PYTHON, reverse_grade),
        Task("website", PAGE_SPEC, WEB, partial(page_grade, browser), "\n".join(PAGE_FACTS)),
        *(from_ace(available[f"code_python:{key}"]) for key in ACE_IDS),
    ]


def opening_goal(task: Task) -> str:
    """Limit the opening writer to the leading goal. Preserve the original for subsequent user turns."""
    sentences = re.split(r"(?<=\.)\s+", task.specification)
    goal = sentences[0]
    if len(sentences) > 1 and re.match("The function should return ", sentences[1]):
        goal += " " + sentences[1]
    goal = re.sub(r"function (?:(?:called|named) )?`[a-zA-Z_]\w*`", "function", goal).replace("`", "")
    language = "Python" if task.environment == PYTHON else "HTML"
    return language + " — " + " ".join(goal.split())


@dataclass(frozen=True)
class SpecUser:
    backend: UserModelBackend

    async def message(self, specification: str, history: list[dict[str, str]], instruction: str) -> str:
        """Generate from the goal and visible dialogue only. Never send the grader to the user model."""
        prompt = json.dumps({"goal": specification, "chat": history}, ensure_ascii=False)
        messages = (
            {"role": "system", "content": USER_STYLE},
            {"role": "user", "content": f"{prompt}\n{instruction}\nCustomer text:"},
        )
        if instruction == REVISE:
            latest = history[-1]["assistant"]
            prior = [entry["customer"] for entry in history if "customer" in entry]
            request = json.dumps(
                {"original job": specification, "prior requests": prior, "latest draft": latest}, ensure_ascii=False
            )
            review = ({"role": "system", "content": REVIEW}, {"role": "user", "content": request})
            critique = await self.backend.generate(UserModelRequest(review, 72, 0, 1))
            if not actionable(critique.text, prior):
                return ""
            # Omit obsolete submissions. Keep the human's previous messages to preserve their commitments.
            context = json.dumps(
                {"original job": specification, "my previous texts": prior, "review of current draft": critique.text},
                ensure_ascii=False,
            )
            messages = ({"role": "system", "content": USER_STYLE}, {"role": "user", "content": context + "\n" + REVISE})
        if instruction == START:
            messages = ({"role": "system", "content": START}, {"role": "user", "content": specification})
        for _ in range(3):
            result = await self.backend.generate(UserModelRequest(messages, 96, 0.6, 0.95))
            text = result.text.strip().strip('"')
            if text and len(text.split()) <= 32 and not re.search(r"```|\b(?:def |assert |grader\b)|<html", text, re.I):
                if instruction == START and (
                    len(text.split()) > 18
                    or (specification.startswith("Python") and "python function" not in text.casefold())
                    or (specification.startswith("HTML") and not re.search(r"page|website", text, re.I))
                    or re.search(r"\w+_\w+|\d+px", text)
                    or re.match(r"(what|which|how|should|would you like|do you|i can)\b", text, re.I)
                ):
                    continue
                if instruction == REVISE and not actionable(text, [e["customer"] for e in history if "customer" in e]):
                    continue
                return text
        if instruction == START:
            raise ValueError("User model could not produce a short opening")
        return "" if instruction == REVISE else "up to you"

    async def reply(
        self, brief: UserBrief, dialogue: Dialogue, text: str, instruction: str, forbidden: Callable[[str], bool]
    ) -> str:
        history = [{"customer": brief.opening_prompt}]
        for question, reply in dialogue.exchanges:
            history.extend([{"assistant": question}, {"customer": reply}])
        history.append({"assistant": text})
        reply = await self.message(brief.task_intent, history, REVISE if instruction == CORRECT else ANSWER)
        if forbidden(reply):
            raise ValueError("Unsafe reply")
        return reply


async def evaluate(
    task: Task,
    arm: Arm,
    opening: str,
    user: SpecUser,
    agent: Model,
    *,
    retries: int,
    previous: dict[str, Dialogue] | None = None,
    retry_control: str | None = None,
) -> dict:
    """Only the environment and the user's visible messages go into the agent context."""
    first = (task.original or task.specification) if arm == Arm.FULL else opening
    if task.attachment:
        first += "\n\n" + task.attachment
    brief = UserBrief(task_intent=task.specification, opening_prompt=first)

    async def attempt(d: Dialogue) -> None:
        while True:
            options: dict = {"temperature": 0}
            if arm == Arm.INTERACTIVE and d.questions < ASK_LIMIT:
                options["tools"] = [OPTIONS]
            turn = await agent(ModelRequest(tuple(d.messages), options))
            d.messages.append(turn.message)
            calls = turn.message.get("tool_calls", [])
            if not calls and (
                "```" in turn.text
                or "def " in turn.text
                or "<html" in turn.text
                or not turn.text.rstrip().endswith("?")
                or arm != Arm.INTERACTIVE
            ):
                result = await task.grade(turn.text)
                d.grades.append(result.passed)
                d.measurements.append(result.observations)
                return
            if d.questions + max(1, len(calls)) > ASK_LIMIT:
                d.stop = "question_limit"
                return
            questions = [(json.loads(c["function"]["arguments"])["question"], c["id"]) for c in calls]
            for question, call_id in questions or [(turn.text, None)]:
                response = await user.reply(brief, d, question, CLARIFY, lambda _: False)
                d.exchanges.append((question, response))
                d.questions += 1
                if call_id is None:
                    d.messages.append({"role": "user", "content": response})
                else:
                    content = json.dumps(
                        {"reply": response, "remaining_questions": ASK_LIMIT - d.questions, "conversation_ended": False}
                    )
                    d.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})

    branches = previous
    if branches is None:
        dialogue = Dialogue([{"role": "system", "content": task.environment}, {"role": "user", "content": first}])
        await attempt(dialogue)
        branches = {"live": dialogue}
    if arm != Arm.FULL:
        await repair(
            branches,
            user,
            brief,
            lambda _: False,
            attempt,
            retries=retries,
            followup=lambda b, _: b,
            retry_control=retry_control,
        )
    return {key: asdict(branch) for key, branch in branches.items()}


async def run(args: argparse.Namespace) -> None:
    backend = OpenAIUserModelBackend(OpenAIUserModelConfig(args.base_url, args.model, api_key=args.api_key))
    user = SpecUser(backend)
    sem = asyncio.Semaphore(args.concurrency)
    saved = {}
    if args.resume:
        for line in args.resume.read_text().splitlines():
            row = json.loads(line)
            key = (row["task_id"], row["arm"])
            if key in saved:
                raise ValueError(f"Repeated input {key}")
            saved[key] = row
    try:
        async with (
            AsyncOpenAI(base_url=args.agent_base_url, api_key=args.agent_api_key) as client,
            async_playwright() as pw,
        ):
            browser = await pw.chromium.launch(executable_path=args.chromium)
            agent = ChatModel(client, args.agent_model, max_tokens=1400)
            with args.output_json.open("x") as output:

                async def one(task: Task) -> None:
                    async with sem:
                        opening = "" if args.resume else await user.message(opening_goal(task), [], START)
                        for arm in args.arms:
                            previous = None
                            if args.resume:
                                row = saved[task.task_id, arm]
                                if row["specification"] != task.specification or row["source"] != (
                                    task.original or task.specification
                                ):
                                    raise ValueError(f"Changed task {task.task_id}")
                                previous = {k: Dialogue(**row[k]) for k in ("live", "generic") if k in row}
                                opening = previous["live"].messages[1]["content"]
                                if task.attachment:
                                    opening = opening.removesuffix("\n\n" + task.attachment)
                            traces = await evaluate(
                                task,
                                arm,
                                opening,
                                user,
                                agent,
                                retries=args.retries,
                                previous=previous,
                                retry_control=args.retry_control,
                            )
                            output.write(
                                json.dumps(
                                    dict(
                                        task_id=task.task_id,
                                        source=task.original or task.specification,
                                        specification=task.specification,
                                        opening_goal=opening_goal(task),
                                        arm=arm,
                                        **traces,
                                    )
                                )
                                + "\n"
                            )
                            output.flush()

                selected = tasks(args.pilot_dir, browser)
                if args.task_id:
                    available = {task.task_id: task for task in selected}
                    selected = [available[key] for key in args.task_id]
                await asyncio.gather(*(one(t) for t in selected))
            await browser.close()
    finally:
        await backend.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry-control", help="Opt in to a paired control with this exact retry message")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="unused")
    parser.add_argument("--agent-base-url", required=True)
    parser.add_argument("--agent-model", required=True)
    parser.add_argument("--agent-api-key", default="unused")
    parser.add_argument("--chromium", type=Path, required=True)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--resume", type=Path, help="Extend recorded branches up to the total retry limit")
    parser.add_argument("--arms", choices=list(Arm), nargs="+", default=list(Arm))
    parser.add_argument("--concurrency", type=int, default=12)
    asyncio.run(run(parser.parse_args()))
