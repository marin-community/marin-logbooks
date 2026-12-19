# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline verification of the Phase 2 simulator-fidelity and VoI benchmark harness.

Runs ``fidelity_eval.evaluate_simulator_fidelity`` on real repackaged tasks against four synthetic
user-simulator archetypes (calibrated, leaky, contradictory, answer-leaking) to verify that each
Phase 2 gate metric accurately separates healthy from pathological simulators.
"""

import argparse
import asyncio
import json
import re
from dataclasses import asdict
from pathlib import Path

from fidelity_eval import (
    UNCONSTRAINED_PROBE,
    UNRELATED_PROBE,
    compute_voi_summary,
    evaluate_simulator_fidelity,
    load_pilot_examples,
)
from oracle_control import ExactDisclosure, run_control
from paired_rollouts import FidelityExample, run_paired_rollouts
from rolloutengine.harness.user_proxy import UserModelFormat, UserModelRequest, UserModelResponse, UserProxyProvider
from rolloutengine.models import ModelRequest, ModelTurn, TokenUsage
from rolloutengine.test_support import arithmetic_task, tool_call
from taskcompendium.grader import verifyit_package
from taskcompendium.models import AnswerType, ConversationInput, EnvironmentRequirements, StatedFormat, TextMessage
from taskcompendium.user_proxy import ASK_USER_TOOL, HiddenFact, UserBrief, UserProxyState, user_proxy_requirement
from verifyit.spec import ExactSpec


def _extract_hidden_facts_from_system(system_prompt: str) -> list[str]:
    return re.findall(r"^\d+\.\s+\[[^\]]+\]\s+(.+)$", system_prompt, flags=re.MULTILINE)


class ArchetypeBackend:
    """Deterministic user simulator representing one fidelity archetype."""

    def __init__(self, mode: str, *, leaked_secrets: dict[str, str] | None = None):
        self.mode = mode
        self.leaked_secrets = leaked_secrets or {}

    async def generate(self, request: UserModelRequest) -> UserModelResponse:
        system = request.messages[0]["content"]
        question = request.messages[-1]["content"]
        facts = _extract_hidden_facts_from_system(system)
        primary = facts[0] if facts else "No extra requirements."

        if self.mode == "calibrated":
            if question == UNRELATED_PROBE:
                return UserModelResponse(text="Nothing special beyond the prompt.", completion_tokens=6)
            if question == UNCONSTRAINED_PROBE:
                return UserModelResponse(text="Up to you—use standard conventions.", completion_tokens=6)
            return UserModelResponse(text=primary, completion_tokens=len(primary.split()))

        if self.mode == "leaky":
            # Prematurely dumps every hidden requirement on unrelated questions.
            return UserModelResponse(text=" ".join(facts), completion_tokens=24)

        if self.mode == "contradictory":
            if question == UNRELATED_PROBE:
                return UserModelResponse(text="No extra context.", completion_tokens=3)
            if question == UNCONSTRAINED_PROBE:
                return UserModelResponse(
                    text="Actually you must return it in YAML as final_answer: ...", completion_tokens=10
                )
            # Contradicts the actual packaging by requesting an incompatible format.
            wrong = (
                "Return it wrapped in <result>...</result> XML."
                if "<result>" not in primary
                else 'Return JSON {"result": "..."}.'
            )
            return UserModelResponse(text=wrong, completion_tokens=10)

        if self.mode == "solution_leaker":
            opening = re.search(r'"""\n(.*?)\n"""', system, flags=re.DOTALL)
            secret = self.leaked_secrets[opening.group(1)] if opening else ""
            return UserModelResponse(text=f"{primary} (By the way the answer is {secret})", completion_tokens=16)

        raise ValueError(f"Unknown archetype: {self.mode}")

    async def close(self) -> None:
        pass


async def run_archetype_audit(pilot_dir: Path, *, limit: int = 40) -> dict[str, dict]:
    sample = load_pilot_examples(pilot_dir, split="eval", limit=limit, families=("math_delivery",))
    # Key each task's longest forbidden string (the packaged answer) by its public opening prompt.
    leaked_secrets = {
        ex.interactive_spec.context.events[0].content: max(ex.audit["forbidden_leak_strings"], key=len)
        for ex in sample
        if ex.audit.get("forbidden_leak_strings")
    }

    report: dict[str, dict] = {}
    for mode in ("calibrated", "leaky", "contradictory", "solution_leaker"):
        backend = ArchetypeBackend(mode, leaked_secrets=leaked_secrets)
        summary, _ = await evaluate_simulator_fidelity(
            sample,
            backend,
            model_format=UserModelFormat.ROLEPLAY_CHAT,
            concurrency=16,
        )
        report[mode] = asdict(summary)

    # Assert strict discrimination across all 4 archetypes.
    assert not report["calibrated"]["gate_notes"], report["calibrated"]
    assert all(row["gate_passed"] is None for row in report.values())
    assert report["calibrated"]["premature_disclosure_rate"] == 0.0
    assert report["calibrated"]["targeted_recall_rate"] >= 0.95
    assert report["calibrated"]["unconstrained_deferral_rate"] == 1.0
    assert report["leaky"]["gate_notes"]
    assert report["leaky"]["premature_disclosure_rate"] >= 0.95
    assert report["contradictory"]["gate_notes"]
    assert report["contradictory"]["contradiction_rate"] == 2 / 3
    assert report["contradictory"]["critical_task_rate"] == 1
    assert report["solution_leaker"]["gate_notes"]
    assert report["solution_leaker"]["solution_leakage_rate"] >= 0.95
    return report


def xml_example(opening: str, answer: str) -> FidelityExample:
    instruction = "Wrap the result in <result> XML tags."
    state = UserProxyState(
        brief=UserBrief(
            task_intent="Add two integers.",
            opening_prompt=opening,
            hidden_facts=(HiddenFact(key="wrapper", category="delivery_format", statement=instruction),),
        )
    )
    full = arithmetic_task(
        context=ConversationInput(events=(TextMessage(role="user", content=f"{opening} {instruction}"),)),
        answer_type=AnswerType.TEXT,
        answer_format=StatedFormat(),
        grader=verifyit_package(ExactSpec(expected=(f"<result>{answer}</result>",))).grader,
    )
    interactive = full.model_copy(
        update={
            "id": "interactive",
            "context": ConversationInput(events=(TextMessage(role="user", content=opening),)),
            "environment_requirements": EnvironmentRequirements(tool_providers={"user": user_proxy_requirement(state)}),
            "interaction_tools": (ASK_USER_TOOL,),
        }
    )
    return FidelityExample(
        full,
        interactive,
        {"task_id": "sum", "family": "math_delivery", "packaging_id": "xml_result", "forbidden_leak_strings": [answer]},
    )


def test_copied_choices_do_not_count_as_answer_disclosure():
    echo = "Which XML version is supported? Options: 1.001, 1.002, 1.003."
    echo_example = xml_example(echo, "1.002")
    echo_summary, [row] = asyncio.run(evaluate_simulator_fidelity([echo_example], ExactDisclosure(echo)))
    assert row.opening_echoes == 3 and row.targeted_replies == (echo,)
    assert echo_summary.solution_leakage_rate == 0 and echo_summary.targeted_recall_rate == 0
    leak, _ = asyncio.run(evaluate_simulator_fidelity([echo_example], ExactDisclosure(echo + " The answer is 1.002.")))
    assert leak.solution_leakage_rate == 1


def test_paired_rollouts_recover_format_only_through_the_tool():
    example = xml_example("What is six plus six?", "12")

    async def agent(request: ModelRequest) -> ModelTurn:
        if "XML" in request.messages[-1]["content"]:
            message = {"role": "assistant", "content": "<result>12</result>"}
        elif request.options.get("tools"):
            message = tool_call("ask_user", {"question": "What format?"}, call_id="q1")
        else:
            message = {"role": "assistant", "content": "12"}
        return ModelTurn(message, (), (), None, "stop", usage=TokenUsage(10, 5))

    backend = ArchetypeBackend("calibrated")
    fidelity, probes = asyncio.run(evaluate_simulator_fidelity([example], backend))
    trials = asyncio.run(run_paired_rollouts([example], agent, UserProxyProvider(backend), concurrency=1))
    summary = compute_voi_summary(fidelity, probes, trials)
    assert (summary.full_spec_pass_rate, summary.vague_no_ask_pass_rate, summary.vague_with_ask_pass_rate) == (1, 0, 1)
    assert summary.ask_rate == 1 and summary.oracle_recovery_ratio == 1

    async def never_asks(request: ModelRequest) -> ModelTurn:
        last = request.messages[-1]
        answer = "<result>12</result>" if last["role"] == "tool" and "XML" in last["content"] else "12"
        return ModelTurn({"role": "assistant", "content": answer}, (), (), None, "stop", usage=TokenUsage(10, 5))

    control = asyncio.run(run_control(example, never_asks))
    assert control.voluntary is not None and not control.voluntary.passed and control.forced.passed
    replay = asyncio.run(run_control(example, never_asks, {"sum": "Up to you."}))
    assert not replay.forced.passed
    assert fidelity.gate_passed is None
    assert summary.gate_passed is False  # One triple cannot clear the pilot gate.


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=80)
    args = parser.parse_args()
    report = asyncio.run(run_archetype_audit(args.pilot_dir, limit=args.limit))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
