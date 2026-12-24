# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched training practice for reviewing an earlier numerical draft."""

from enum import StrEnum

from experiments.post_training.capabilities172 import sequence_practice


class Treatment(StrEnum):
    REVIEW = "review"
    GUIDED = "guided"


_REVIEW = "Please check your last answer. Keep it if it is right, or fix it if needed. Return only the final integer."
_GUIDANCE = (
    "For each quantity, trace the specified source back through the conversation before calculating.",
    "Trace where each quantity came from in the conversation before doing the calculation.",
)


def example(seed: int, block: int, index: int, treatment: Treatment) -> sequence_practice.Example:
    """Append a plausible draft and a matched customer check to a recall history."""
    treatment = Treatment(treatment)
    source = sequence_practice.with_foils(seed, block, index, sequence_practice.Treatment.RECALL)
    base = source.example
    # Shift the draft allocation separately from the source story's block rotation.
    assignment = (index + block // 4) % 4
    draft = (base.expected, base.expected, source.wrong_a, source.wrong_b)[assignment]
    guidance = _GUIDANCE[(block // 16 + index // 4) % len(_GUIDANCE)] if treatment == Treatment.GUIDED else ""
    request = f"{_REVIEW} {guidance}".strip()
    return sequence_practice.Example(
        case_id=base.case_id.replace("sequence-", "revision-", 1),
        domain=base.domain.replace("sequence_", "revision_", 1),
        messages=(*base.messages, {"role": "assistant", "content": draft}, {"role": "user", "content": request}),
        expected=base.expected,
    )
