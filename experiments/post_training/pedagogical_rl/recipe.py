# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Settings shared by the artifact builder and the single-node research runtime."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Run:
    output: str
    model: str
    model_revision: str
    data_revision: str
    seed: int
    steps: int
    thinking_budget: int
    method: str = "teacher"
    screen: str | None = None
    prior_student: str | None = None
    prompts: int = 2
    samples: int = 6
    rank: int = 16
    dropout: float = 0.0
    learning_rate: float = 2e-4
    temperature: float = 0.9
    top_p: float = 0.95
    generator_devices: int = 4
    learner_devices: int = 4
