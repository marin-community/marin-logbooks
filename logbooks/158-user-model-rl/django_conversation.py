# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run matched Snowball editing sessions with full issues or a private spec-conditioned customer."""

import argparse
import asyncio
import difflib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

from django_grades import SUITES, check
from openai import AsyncOpenAI
from repair import NO_FEEDBACK, actionable
from rolloutengine.chat import ChatModel
from rolloutengine.models import ContextRejected, Model, ModelRequest
from spec_interaction import ANSWER, ASK_LIMIT, USER_STYLE, Arm

SNOWBALL = "open-athena/Marin-Snowball-67B-A2B-v0.1"
CUSTOMER = "Qwen/Qwen3-32B"
SYSTEM = """You are editing Django. Use your repository tools to inspect and change the real source files.
Only Django Python source is available. Changes persist. Use one tool call per turn.
Ask the customer if a choice affects what they want. Once you have made your edits,
give the customer a concise summary of what changed in a normal message. Do not claim to have run tests."""
OPEN = """Write the very first casual message you would send to a coding agent working on Django.
Give the feature or place you are working on and your rough need or symptom. Leave the exact behavior, edge cases,
argument names, API details and implementation ideas for later. Do not just rephrase the issue title.
Under 16 words. No explanations."""
FIX = """You just tried this change. Compare the current patch and the agent's description to your original issue.
Mention ONE specific thing that still needs to change. Prefer an omitted requirement or a concrete symptom.
Don't repeat a request, ask for a general review, describe the implementation, or assume an extra requirement.
If there is no new concrete detail to add, respond only UNSURE. Otherwise write one casual sentence under 24 words."""
MAX_TURNS = 20
MAX_SUBMISSIONS = 4


def tool(name: str, description: str, **fields: str) -> dict:
    props = {k: {"type": "string", "description": v} for k, v in fields.items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(fields)},
        },
    }


TOOLS = [
    tool("search", "Find a literal string in source. Returns matching paths and line numbers.", query="literal text"),
    tool(
        "read",
        "Read 80 lines from a source file.",
        path="path starting with django/",
        start="first line number, 1-based",
    ),
    tool(
        "edit",
        "Replace one unique exact substring of a file.",
        path="path starting with django/",
        old="literal text including whitespace",
        new="replacement",
    ),
]
ASK = tool("ask_user", "Ask the customer a short question about what they need.", question="question")


@dataclass
class Workspace:
    """Hold edits in memory. The model can only name files in the source inventory."""

    source: dict[str, str]
    changes: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, base: Path) -> "Workspace":
        return cls(
            {
                str(p.relative_to(base)): p.read_text()
                for p in sorted((base / "django").rglob("*.py"))
                if not p.is_symlink()
            }
        )

    def patch(self) -> str:
        return "".join(
            "".join(difflib.unified_diff(self.source[k].splitlines(True), v.splitlines(True), fromfile=k, tofile=k))
            for k, v in self.changes.items()
        )

    def apply(self, name: str, args: dict) -> str:
        if name == "search":
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                return "Give a nonempty literal string."
            hits = []
            for key, original in self.source.items():
                text = self.changes.get(key, original)
                if query not in text:
                    continue
                for i, line in enumerate(text.splitlines(), 1):
                    if query in line:
                        hits.append(f"{key}:{i}: {line[:200]}")
                        if len(hits) == 30:
                            return "\n".join(hits)
            return "\n".join(hits) or "No matches. Search for a shorter literal."
        path = str(args.get("path", ""))
        if path not in self.source:
            return "Unknown path. Use search to find a file."
        current = self.changes.get(path, self.source[path])
        if name == "read":
            start = str(args.get("start", 1))
            if not start.isdecimal() or len(start) > 7 or int(start) < 1:
                return "Give a positive line number."
            i = int(start) - 1
            return "\n".join(current.splitlines()[i : i + 80])[:6200] or "Past end of file."
        if name != "edit":
            return "Unknown tool."
        old, new = args.get("old"), args.get("new")
        if not isinstance(old, str) or not old or not isinstance(new, str) or current.count(old) != 1:
            return "No edit made. Supply a unique exact match and replacement."
        self.changes[path] = current.replace(old, new, 1)
        return "Edited " + path


async def customer(model: Model, issue: str, chat: list[dict], request: str, instruction: str) -> str:
    prompt = json.dumps({"original issue": issue, "conversation": chat, "latest": request}, ensure_ascii=False)
    messages = ({"role": "system", "content": USER_STYLE}, {"role": "user", "content": prompt + "\n" + instruction})
    for _ in range(3):
        turn = await model(ModelRequest(messages, {"temperature": 0.65, "top_p": 0.95}))
        reply = turn.text.strip().strip('"')
        if reply.upper().strip(".") == "UNSURE":
            return ""
        if turn.stop_reason == "length" or "```" in reply or len(reply.split()) > (18 if instruction == OPEN else 32):
            continue
        if actionable(reply, [m["user"] for m in chat if "user" in m]):
            return reply
    return ""


async def episode(tree: Path, arm: Arm, agent: Model, user: Model) -> dict:
    issue = json.loads((tree / "row.json").read_text())["problem_statement"]
    ws = Workspace.load(tree / "base")
    opening = issue if arm == Arm.FULL else await customer(user, issue, [], "", OPEN)
    if not opening:
        raise ValueError(f"Missing opener for {tree.name}")
    messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": opening}]
    chat: list[dict[str, str]] = [{"user": opening}]
    grades = []
    questions: int = 0
    previous_patch = None
    stop = "turn_limit"
    for _ in range(MAX_TURNS):
        tools = [*TOOLS, ASK] if arm == Arm.INTERACTIVE and questions < ASK_LIMIT else TOOLS
        try:
            turn = await agent(ModelRequest(tuple(messages), {"temperature": 0, "tools": tools}))
        except ContextRejected:
            stop = "context_limit"
            break
        if turn.stop_reason == "length":
            stop = "truncated"
            break
        messages.append(turn.message)
        calls = turn.message.get("tool_calls", [])
        if calls:
            for call in calls:
                func = call["function"]
                try:
                    args = json.loads(func["arguments"])
                except json.JSONDecodeError:
                    args = None
                if not isinstance(args, dict):
                    answer = "Provide a JSON object of arguments."
                elif func["name"] == "ask_user" and ASK in tools and questions < ASK_LIMIT and args.get("question"):
                    questions += 1
                    question = str(args["question"])
                    answer = await customer(user, issue, chat, question, ANSWER) or "up to you"
                    chat.extend([{"question": question}, {"user": answer}])
                else:
                    answer = ws.apply(func["name"], args)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": answer})
            continue
        if arm == Arm.INTERACTIVE and not ws.changes and turn.text.rstrip().endswith("?") and questions < ASK_LIMIT:
            questions += 1
            reply = await customer(user, issue, chat, turn.text, ANSWER) or "up to you"
            chat.extend([{"question": turn.text}, {"user": reply}])
            messages.append({"role": "user", "content": reply})
            continue
        draft = ws.patch()
        chat.append({"agent": turn.text, "patch": draft})
        result = await check(tree, ws.changes)
        grades.append(asdict(result))
        if result.passed or arm == Arm.FULL or len(grades) >= MAX_SUBMISSIONS:
            stop = "passed" if result.passed else "submission_limit"
            break
        if draft == previous_patch:
            stop = "unchanged"
            break
        previous_patch = draft
        # Only public requirements and customer-visible events. Omit older drafts and private test output.
        prior = [{k: v for k, v in m.items() if k != "patch"} for m in chat[:-1]]
        reply = await customer(user, issue, prior, json.dumps(chat[-1]), FIX)
        if not reply:
            stop = NO_FEEDBACK
            break
        chat.append({"user": reply})
        messages.append({"role": "user", "content": reply})
    return dict(task_id=tree.name, arm=arm, source=issue, chat=chat, messages=messages, grades=grades, stop=stop)


def client(job: str) -> AsyncOpenAI:
    token = subprocess.check_output(["cloudflared", "access", "token", "--app=https://iris.oa.dev"], text=True).strip()
    return AsyncOpenAI(
        base_url=f"https://iris.oa.dev/proxy/serve.{job}/v1",
        api_key="unused",
        default_headers={"cf-access-token": token},
        timeout=400,
    )


async def run(args: argparse.Namespace) -> None:
    async with client(args.agent) as agent_client, client(args.user) as user_client:
        for api, name in ((agent_client, SNOWBALL), (user_client, CUSTOMER)):
            assert name in [m.id for m in (await api.models.list()).data]
        agent = ChatModel(agent_client, SNOWBALL, 4096, context_window=32768)
        user = ChatModel(user_client, CUSTOMER, 120)
        with args.output.open("x") as out:

            async def one(key: str, arm: Arm) -> None:
                row = await episode(args.root.resolve() / key, arm, agent, user)
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(key, arm, row["stop"], len(row["messages"]), [g["passed"] for g in row["grades"]], flush=True)

            await asyncio.gather(*(one(key, arm) for key in args.tasks for arm in args.arms))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=list(SUITES), choices=list(SUITES))
    parser.add_argument(
        "--arms", nargs="+", type=Arm, choices=[Arm.FULL, Arm.INTERACTIVE], default=[Arm.FULL, Arm.INTERACTIVE]
    )
    asyncio.run(run(parser.parse_args()))
