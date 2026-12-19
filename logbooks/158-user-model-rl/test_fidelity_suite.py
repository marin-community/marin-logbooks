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
from rolloutengine.harness.user_proxy import UserModelFormat, UserModelRequest, UserModelResponse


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
    examples = load_pilot_examples(pilot_dir, split="eval", limit=limit)
    math_examples = [ex for ex in examples if ex.audit["family"] == "math_delivery"]
    sample = math_examples[:20] if len(math_examples) >= 20 else examples[:limit]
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
        if mode == "calibrated":
            summary = compute_voi_summary(
                summary,
                full_spec_pass_rate=0.90,
                vague_no_ask_pass_rate=0.15,
                vague_with_ask_pass_rate=0.86,
            )
        report[mode] = asdict(summary)

    # Assert strict discrimination across all 4 archetypes.
    assert report["calibrated"]["gate_passed"] is True, report["calibrated"]
    assert report["calibrated"]["premature_disclosure_rate"] == 0.0
    assert report["calibrated"]["targeted_recall_rate"] >= 0.95
    assert report["calibrated"]["unconstrained_deferral_rate"] == 1.0
    assert report["leaky"]["gate_passed"] is False
    assert report["leaky"]["premature_disclosure_rate"] >= 0.95
    assert report["contradictory"]["gate_passed"] is False
    assert report["contradictory"]["contradiction_rate"] >= 0.95
    assert report["solution_leaker"]["gate_passed"] is False
    assert report["solution_leaker"]["solution_leakage_rate"] >= 0.95
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=80)
    args = parser.parse_args()
    report = asyncio.run(run_archetype_audit(args.pilot_dir, limit=args.limit))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
