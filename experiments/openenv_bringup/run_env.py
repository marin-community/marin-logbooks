# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run graded OpenEnv rollouts for one environment against a served chat model.

Examples:
    python -m experiments.openenv_bringup.run_env data_analysis --base-url ... --episodes 20

The driver writes one JSONL file with every trajectory and prints a summary
table. It never lands trajectories in the repository; callers upload them to
object storage from an in-region job.
"""

import argparse
import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from experiments.openenv_bringup.roller import ChatModel, run_tool_episode

logger = logging.getLogger(__name__)

GENERIC_SYSTEM = (
    "You are an autonomous agent solving a task in a simulated environment. "
    "Use the provided tools to inspect state and act. Prefer a small number of decisive tool calls "
    "over long exploration. When the task is complete, call the submission or verification tool the "
    "environment provides. Never invent tool results. You may think briefly before each call."
)

CALENDAR_ALICE_TOKEN = "ya29.A0ARrdaM-k9Vq7GzY2pL4mQf8sN1xT0bR3uHcJWv5yKzP6eF2.qwErTyUIopASDfGhJkLzXcVbNm12_34-56"

AWM_VERIFY_TOOL = {
    "type": "function",
    "function": {
        "name": "verify",
        "description": "Run the environment's verifier over the database changes you made.",
        "parameters": {
            "type": "object",
            "properties": {
                "verifier_mode": {"type": "string", "enum": ["code"], "description": "Use code mode."},
                "final_answer": {"type": "string", "description": "Optional final answer."},
            },
        },
    },
}

AWM_DONE_TOOL = {
    "type": "function",
    "function": {
        "name": "done",
        "description": "End the episode after verification.",
        "parameters": {
            "type": "object",
            "properties": {"keep_session": {"type": "boolean", "default": False}},
        },
    },
}


def _client(name: str, base_url: str, message_timeout_s: float = 900.0):
    if name == "data_analysis_env":
        from data_analysis_env import DataAnalysisEnv

        return DataAnalysisEnv(base_url=base_url, message_timeout_s=message_timeout_s)
    if name == "finqa_env":
        from finqa_env import FinQAEnv

        return FinQAEnv(base_url=base_url, message_timeout_s=message_timeout_s)
    if name == "ortools_env":
        from ortools_env import ORToolsEnv

        return ORToolsEnv(base_url=base_url, message_timeout_s=message_timeout_s)
    if name == "sql_optim_env":
        from sql_optim_env import SQLOptimEnv

        return SQLOptimEnv(base_url=base_url, message_timeout_s=message_timeout_s)
    if name == "agent_world_model_env":
        from agent_world_model_env import AWMEnv

        return AWMEnv(base_url=base_url, message_timeout_s=message_timeout_s)
    if name == "kernrl":
        from kernrl import kernrl_env

        return kernrl_env(base_url=base_url, message_timeout_s=message_timeout_s)
    raise ValueError(f"unknown environment {name}")


async def _calendar_rollout(chat: ChatModel, base_url: str, episodes: int, scenario: dict) -> list[dict]:
    """Drive the calendar scenario and score its SQL verifiers after each episode."""

    from calendar_env import CalendarEnv

    env = CalendarEnv(base_url=base_url, database_id="rollout", access_token=CALENDAR_ALICE_TOKEN)
    seed_sql = await asyncio.to_thread(env.get_sample_sql)
    tool_dicts = await asyncio.to_thread(env.list_tools)
    schemas = []
    for tool in tool_dicts:
        parameters = tool.get("inputSchema") or tool.get("input_schema") or tool.get("parameters") or {}
        schemas.append(
            {"type": "function", "function": {"name": tool["name"], "description": tool.get("description", ""), "parameters": parameters}}
        )
    queries = [v["validation_config"]["query"] for v in scenario["verifiers"]]
    expected = [v["validation_config"]["expected_value"] for v in scenario["verifiers"]]
    records = []
    for index in range(episodes):
        started = time.monotonic()
        await asyncio.to_thread(env.reset, sql_content=seed_sql)
        messages = [
            {"role": "system", "content": scenario["system_prompt"]},
            {"role": "user", "content": scenario["user_prompt"]},
        ]
        events = []
        rewards = []
        for turn in range(20):
            assistant = await chat.complete(messages, schemas, max_tokens=4096)
            messages.append(assistant)
            events.append({"turn": turn, "assistant": assistant})
            calls = assistant["tool_calls"]
            if not calls:
                break
            for call in calls:
                arguments = json.loads(call["function"]["arguments"] or "{}")
                observation = await asyncio.to_thread(env.call_tool, call["function"]["name"], arguments)
                reward = getattr(observation, "reward", None)
                if reward is not None:
                    rewards.append(float(reward))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(
                            {"success": observation.success, "result": observation.tool_result, "error": observation.error_message},
                            default=str,
                        )[:16000],
                    }
                )
                events.append(
                    {
                        "turn": turn,
                        "tool": call["function"]["name"],
                        "arguments": arguments,
                        "reward": reward,
                        "observation": observation.model_dump(mode="json"),
                    }
                )
        state = await asyncio.to_thread(env.state, queries)
        passes = []
        for check in state.get("verification_results", []):
            rows = check.get("result") or []
            value = next(iter(rows[0].values())) if rows else None
            passes.append(value)
        passed = sum(1 for got, want in zip(passes, expected) if got == want)
        records.append(
            {
                "env": "calendar_env",
                "episode": index,
                "task": {"scenario": "demo_q4_tidy", "verifier_count": len(queries)},
                "messages": messages,
                "events": events,
                "state": state,
                "reward": passed / len(queries) if queries else 0.0,
                "rewards": rewards,
                "done": True,
                "turns": len(events),
                "elapsed_s": time.monotonic() - started,
                "verifier_values": passes,
                "verifier_expected": expected,
            }
        )
    return records


def _json_from_reply(text: str) -> dict:
    """Parse the outermost JSON object from a model reply."""

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("reply contains no JSON object")
    return json.loads(match.group(0))


def _code_from_reply(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


async def _sql_optim_rollout(
    chat: ChatModel, base_url: str, episodes: int, seed: int = 0, max_tokens: int = 8192
) -> list[dict]:
    from sql_optim_env import SQLOptimAction, SQLOptimEnv

    task_ids = [
        "task_1_basic_antipatterns",
        "task_2_correlated_subqueries",
        "task_3_wildcard_scan",
        "task_4_implicit_join",
        "task_5_window_functions",
    ]
    records = []
    async with SQLOptimEnv(base_url=base_url) as env:
        for index in range(episodes):
            task_id = task_ids[(seed + index) % len(task_ids)]
            started = time.monotonic()
            result = await env.reset(task_id=task_id)
            obs = result.observation
            messages = [
                {"role": "system", "content": GENERIC_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"{obs.task_description}\n\nSlow query:\n```sql\n{obs.sql_query}\n```\n\n"
                        f"Schema:\n{obs.schema_info}\n\n"
                        'Reply with a single JSON object only, with keys "suggestions" (a list of objects with '
                        '"issue_type", "line", "description", "severity" and "fix"), "optimized_query" (the complete '
                        'rewritten SQL), "summary", "estimated_improvement" and "approved".'
                    ),
                },
            ]
            events = []
            rewards = []
            done = False
            state = None
            for turn in range(3):
                assistant = await chat.complete(messages, None, max_tokens=max_tokens)
                messages.append(assistant)
                events.append({"turn": turn, "assistant": assistant})
                try:
                    payload = _json_from_reply(assistant["content"])
                except (ValueError, json.JSONDecodeError) as exc:
                    events.append({"turn": turn, "parse_error": str(exc)})
                    break
                result = await env.step(
                    SQLOptimAction(
                        suggestions=payload.get("suggestions", []),
                        optimized_query=payload.get("optimized_query", ""),
                        summary=payload.get("summary", ""),
                        estimated_improvement=payload.get("estimated_improvement", ""),
                        approved=bool(payload.get("approved", False)),
                    )
                )
                obs = result.observation
                reward = result.reward
                if reward is not None:
                    rewards.append(float(reward))
                events.append(
                    {
                        "turn": turn,
                        "action": payload,
                        "reward": reward,
                        "done": result.done,
                        "observation": obs.model_dump(mode="json"),
                        "metadata": result.metadata,
                    }
                )
                if result.done:
                    done = True
                    break
                feedback = (result.metadata or {}).get("feedback") or {}
                messages.append(
                    {
                        "role": "user",
                        "content": "Execution feedback from the environment:\n"
                        + json.dumps({"feedback": feedback, "last_execution": obs.last_execution}, default=str)[:12000]
                        + "\nReturn an improved JSON action.",
                    }
                )
            state = (await env.state()).model_dump(mode="json")
            records.append(
                {
                    "env": "sql_optim_env",
                    "episode": index,
                    "task": {"task_id": task_id},
                    "messages": messages,
                    "events": events,
                    "state": state,
                    "reward": rewards[-1] if rewards else 0.0,
                    "rewards": rewards,
                    "done": done,
                    "turns": len(events),
                    "reset_s": reset_s,
                    "elapsed_s": time.monotonic() - started,
                }
            )
            record = records[-1]
            assistants = [event["assistant"] for event in events if "assistant" in event]
            logger.info(
                "kernrl episode timing %s",
                json.dumps(
                    {
                        "episode": index,
                        "problem_id": problem_id,
                        "model_s": round(sum(a.get("completion_s") or 0.0 for a in assistants), 3),
                        "completion_tokens": sum(a.get("completion_tokens") or 0 for a in assistants),
                        "reasoning_tokens": sum(a.get("reasoning_tokens") or 0 for a in assistants),
                        "env_s": round(sum(e.get("env_step_s") or 0.0 for e in events), 3),
                        "reset_s": round(reset_s, 3),
                        "turns": record["turns"],
                        "reward": record["reward"],
                    }
                ),
            )
    return records


async def _kernrl_rollout(
    chat: ChatModel,
    base_url: str,
    episodes: int,
    levels: tuple[int, ...],
    seed: int = 0,
    max_turns: int = 4,
    max_tokens: int = 2048,
) -> list[dict]:
    from kernrl import KernelAction, kernrl_env

    problems_dir = Path(_kernrl_problems_dir())
    problem_ids = []
    for level in levels:
        for path in sorted((problems_dir / f"level{level}").glob("*.py")):
            problem_ids.append(f"L{level}_{path.stem}")
    chosen = [problem_ids[(seed + i) % len(problem_ids)] for i in range(episodes)]
    records = []
    async with kernrl_env(base_url=base_url) as env:
        for index, problem_id in enumerate(chosen):
            started = time.monotonic()
            reset_started = time.monotonic()
            result = await env.reset(problem_id=problem_id)
            reset_s = time.monotonic() - reset_started
            obs = result.observation
            events = []
            rewards = []
            done = False
            messages = [
                {"role": "system", "content": GENERIC_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Problem {obs.problem_id}:\n{obs.problem_description}\n\n"
                        f"Reference PyTorch implementation:\n```python\n{obs.reference_code}\n```\n\n"
                        "Write an optimized Triton (or CUDA) implementation that produces the same output. "
                        "Reply with one Python code block only. Define `class Model(torch.nn.Module)` with a "
                        "`forward` that matches the reference interface, as in the reference file."
                    ),
                },
            ]
            for turn in range(max_turns):
                assistant = await chat.complete(messages, None, max_tokens=max_tokens)
                messages.append(assistant)
                events.append({"turn": turn, "assistant": assistant})
                code = _code_from_reply(assistant["content"])
                if not code:
                    events.append({"turn": turn, "note": "empty code reply"})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Your reply contained no code. Reply with one Python code block that defines "
                            "`class Model(torch.nn.Module)`.",
                        }
                    )
                    continue
                step_started = time.monotonic()
                result = await env.step(KernelAction(code=code))
                step_s = time.monotonic() - step_started
                obs = result.observation
                reward = result.reward
                if reward is not None:
                    rewards.append(float(reward))
                events.append(
                    {
                        "turn": turn,
                        "code": code,
                        "reward": reward,
                        "done": result.done,
                        "env_step_s": step_s,
                        "observation": obs.model_dump(mode="json"),
                    }
                )
                logger.info(
                    "kernrl timing %s",
                    json.dumps(
                        {
                            "episode": index,
                            "turn": turn,
                            "model_s": round(assistant.get("completion_s") or 0.0, 3),
                            "completion_tokens": assistant.get("completion_tokens"),
                            "reasoning_tokens": assistant.get("reasoning_tokens"),
                            "env_s": round(step_s, 3),
                            "finish_reason": assistant.get("finish_reason"),
                        }
                    ),
                )
                if result.done:
                    done = True
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Evaluation feedback:\n{obs.feedback}\n"
                            f"compilation_success={obs.compilation_success} correctness_pass={obs.correctness_pass} "
                            f"speedup={obs.speedup} max_diff={obs.max_diff}\n"
                            "Return an improved kernel in one Python code block."
                        ),
                    }
                )
            state = (await env.state()).model_dump(mode="json")
            records.append(
                {
                    "env": "kernrl",
                    "episode": index,
                    "task": {"problem_id": problem_id},
                    "messages": messages,
                    "events": events,
                    "state": state,
                    "reward": rewards[-1] if rewards else 0.0,
                    "rewards": rewards,
                    "done": done,
                    "turns": len(events),
                    "reset_s": reset_s,
                    "elapsed_s": time.monotonic() - started,
                }
            )
            record = records[-1]
            assistants = [event["assistant"] for event in events if "assistant" in event]
            logger.info(
                "kernrl episode timing %s",
                json.dumps(
                    {
                        "episode": index,
                        "problem_id": problem_id,
                        "model_s": round(sum(a.get("completion_s") or 0.0 for a in assistants), 3),
                        "completion_tokens": sum(a.get("completion_tokens") or 0 for a in assistants),
                        "reasoning_tokens": sum(a.get("reasoning_tokens") or 0 for a in assistants),
                        "env_s": round(sum(e.get("env_step_s") or 0.0 for e in events), 3),
                        "reset_s": round(reset_s, 3),
                        "turns": record["turns"],
                        "reward": record["reward"],
                    }
                ),
            )
    return records


def _kernrl_problems_dir() -> str:
    import kernrl.server.kernrl_environment as environment

    return str(Path(environment.__file__).parent.parent / "problems")


async def _awm_task_list(env: Any) -> list[dict]:
    from openenv.core.env_server.mcp_types import CallToolAction

    result = await env.step(CallToolAction(tool_name="__list_scenarios__", arguments={}))
    observation = result.observation
    scenarios = getattr(observation, "scenarios", None) or (observation.model_dump().get("scenarios"))
    if not scenarios:
        raise RuntimeError(f"AWM scenario listing failed: {observation.model_dump()}")
    return scenarios


async def _mcp_rollout(
    chat: ChatModel,
    env_name: str,
    base_url: str,
    episodes: int,
    *,
    seed: int = 0,
    split: str = "eval_verified",
    max_turns: int | None = None,
    max_tokens: int = 8192,
) -> list[dict]:
    records = []
    async with _client(env_name, base_url) as env:
        if env_name == "agent_world_model_env":
            scenarios = await _awm_task_list(env)
            picks = [scenarios[(seed + i) % len(scenarios)] for i in range(episodes)]
        for index in range(episodes):
            started = time.monotonic()
            scenario_tools = None
            if env_name == "data_analysis_env":
                task = {"split": split, "seed": seed + index}
                result = await env.reset(split=split, seed=seed + index)
                prompt = result.observation.metadata["prompt"]
                extra_tools = None
            elif env_name == "finqa_env":
                task = {"seed": seed + index}
                result = await env.reset(seed=seed + index)
                meta = result.observation.metadata
                prompt = (
                    f"Question: {meta['question']}\nCompany: {meta['company']}\n\n"
                    "Inspect the company's tables, query them, and submit the final answer with `submit_answer`.\n"
                    "Answer protocol: submit a bare number only, with no words, units, percent signs or symbols.\n"
                    "A percentage is submitted as its decimal fraction (78.3% -> 0.783). If the question asks for\n"
                    "several values, submit them as a comma-separated list of bare numbers in the asked order."
                )
                extra_tools = None
            elif env_name == "ortools_env":
                problem = ORTOOLS_PROBLEMS[(seed + index) % len(ORTOOLS_PROBLEMS)]
                size = ORTOOLS_SIZES[problem]
                task = {"problem": problem, "size": size, "level": 1, "seed": seed + index}
                result = await env.reset(
                    problem=problem,
                    size=size,
                    level=1,
                    seed=seed + index,
                    compute_budget_s=90.0,
                    python_timeout_s=60.0,
                    max_python_calls=8,
                    reference_time_limit_s=5.0,
                )
                prompt = (
                    result.observation.metadata["prompt"]
                    + "\n\nAnswer protocol: stop experimenting and call `submit_solution` with your best "
                    "feasible solution no later than your sixth tool call, even if you have not matched the "
                    "reference. Every response reports the remaining compute budget; do not spend it all. "
                    "An episode that never submits scores -1."
                )
                extra_tools = None
            elif env_name == "agent_world_model_env":
                from openenv.core.env_server.mcp_types import ListToolsAction

                scenario = picks[index]
                scenario_name = scenario["name"]
                task_idx = ((seed + index) // len(scenarios)) % 10
                task = {"scenario": scenario_name, "task_idx": task_idx}
                result = await env.reset(scenario=scenario_name, task_idx=task_idx)
                observation = result.observation
                listed = await env.step(ListToolsAction())
                scenario_tools = getattr(listed.observation, "tools", None)
                if not scenario_tools:
                    raise RuntimeError(f"AWM scenario {scenario_name} listed no tools")
                prompt = (
                    f"Task: {observation.task}\n\n"
                    "Use the scenario's tools to change the database state so the task is satisfied, then call "
                    "`verify` with verifier_mode=code and finally `done`."
                )
                extra_tools = [AWM_VERIFY_TOOL, AWM_DONE_TOOL]
            else:
                raise ValueError(env_name)
            outcome = await run_tool_episode(
                chat,
                env,
                env_name=env_name,
                episode=index,
                task=task,
                prompt=prompt,
                system_prompt=GENERIC_SYSTEM,
                extra_tools=extra_tools,
                tools=scenario_tools if env_name == "agent_world_model_env" else None,
                nudge=(
                    "Your compute budget is exhausted. Call `submit_solution` now with the best feasible "
                    "solution you have already computed; do not run more code."
                    if env_name == "ortools_env"
                    else None
                ),
                max_turns=max_turns
                or (20 if env_name == "data_analysis_env" else (5 if env_name == "ortools_env" else 14)),
                max_tokens=max_tokens,
            )
            records.append(outcome.record)
            logger.info(
                "%s episode %d reward=%s turns=%d elapsed=%.0fs",
                env_name,
                index,
                outcome.record["reward"],
                outcome.record["turns"],
                outcome.record["elapsed_s"],
            )
    return records


ORTOOLS_PROBLEMS = ["jobshop", "rcpsp", "cvrp", "cvrptw", "tardiness", "rostering", "timetabling"]
ORTOOLS_SIZES = {
    "jobshop": "6x6",
    "rcpsp": "j10",
    "cvrp": "n20",
    "cvrptw": "n25",
    "tardiness": "n10",
    "rostering": "4x1",
    "timetabling": "c10",
}


async def _run(
    env_name: str,
    model_url: str,
    env_url: str,
    model: str,
    episodes: int,
    seed: int,
    out: Path,
    split: str = "eval_verified",
    reasoning_effort: str = "low",
    max_turns: int | None = None,
    max_tokens: int = 8192,
) -> None:
    chat = ChatModel(base_url=model_url, model=model, reasoning_effort=reasoning_effort)
    if env_name == "calendar_env":
        scenario = json.loads((Path(__file__).parent / "calendar_scenario.json").read_text())
        records = await _calendar_rollout(chat, env_url, episodes, scenario)
    elif env_name == "sql_optim_env":
        records = await _sql_optim_rollout(chat, env_url, episodes, seed=seed, max_tokens=max_tokens)
    elif env_name == "kernrl":
        records = await _kernrl_rollout(
            chat, env_url, episodes, (1, 2), seed=seed, max_turns=max_turns or 4, max_tokens=max_tokens
        )
    else:
        records = await _mcp_rollout(
            chat, env_name, env_url, episodes, seed=seed, split=split, max_turns=max_turns, max_tokens=max_tokens
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, default=str) + "\n")
    rewards = [record.get("reward") for record in records]
    numeric = [r for r in rewards if isinstance(r, (int, float))]
    summary = {
        "env": env_name,
        "episodes": len(records),
        "mean_reward": sum(numeric) / len(numeric) if numeric else None,
        "nonzero": sum(1 for r in numeric if r > 0),
        "elapsed_s": sum(record["elapsed_s"] for record in records),
    }
    (out.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("env", choices=[
        "data_analysis_env",
        "finqa_env",
        "ortools_env",
        "sql_optim_env",
        "calendar_env",
        "agent_world_model_env",
        "kernrl",
    ])
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible chat endpoint")
    parser.add_argument("--env-url", required=True, help="Environment server base URL")
    parser.add_argument("--model", default="glm-5.3")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", default="eval_verified", help="data_analysis split")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(_run(args.env, args.base_url, args.env_url, args.model, args.episodes, args.seed, args.out, args.split, args.reasoning_effort, args.max_turns, args.max_tokens))


if __name__ == "__main__":
    main()
