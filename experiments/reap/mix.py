# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What the REAP calibration set is made of."""

from dataclasses import dataclass

SAMPLES_PER_PROMPT = 128
"""Positions per prompt whose expert inputs are kept."""


@dataclass(frozen=True)
class Category:
    prompts: int
    max_tokens: int
    sources: tuple[str, ...]
    """Prefixes of catalog names."""


_NEMOTRON = "sft/source/nemotron_sft_v3"
MIX = {
    "swe_agentic": Category(
        2458,
        16384,
        (
            "sft/source/open_swe_traces",
            f"{_NEMOTRON}/swe_v1",
            f"{_NEMOTRON}/swe_v2",
            "sft/source/calibforge-relay",
            "sft/source/agenttrove",
            "sft/source/glm-5.2-kernelgym",
        ),
    ),
    "tool_use": Category(1229, 16384, (f"{_NEMOTRON}/opencode_v1", "sft/source/science-tool-use")),
    "math": Category(
        1229,
        8192,
        tuple(f"{_NEMOTRON}/{name}" for name in ("math_v2", "math_v3", "math_v4", "math_proofs_v1", "math_proofs_v2")),
    ),
    "chat_safety": Category(
        983,
        4096,
        (
            f"{_NEMOTRON}/instruction_following_chat_v2",
            f"{_NEMOTRON}/instruction_following_chat_v3/chat",
            "sft/source/ultrachat",
            "sft/source/wildchat",
            f"{_NEMOTRON}/safety",
        ),
    ),
    "code": Category(983, 8192, (f"{_NEMOTRON}/competitive_programming_v2",)),
    "instruction_following": Category(655, 4096, (f"{_NEMOTRON}/instruction_following_chat_v3/instruction_following",)),
    "science_multilingual": Category(327, 8192, (f"{_NEMOTRON}/science_v2", f"{_NEMOTRON}/multilingual_v2")),
    "plain_text": Category(328, 4096, ("pretrain/source",)),
}
