# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact-token forcing and prediction-position route alignment for v3."""

import numpy as np
import torch

TRACE_KEY = "mochi_frozen_answer_ids"


class FrozenAnswerProcessor:
    def __init__(self, tokens: list[int]):
        if not tokens or any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError("A frozen answer needs nonnegative integer token IDs")
        self.tokens = tuple(tokens)

    def __call__(self, output_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        if tuple(output_ids) != self.tokens[: len(output_ids)] or len(output_ids) >= len(self.tokens):
            raise ValueError("Serving departed from the frozen answer prefix")
        token = self.tokens[len(output_ids)]
        value = logits[token].clone()
        logits.fill_(float("-inf"))
        logits[token] = value
        return logits


def full_prediction_routes(captured: np.ndarray, prompt_tokens: int, response_tokens: int) -> np.ndarray:
    """Retain every scored input position; append one unscored causal tail."""
    expected = prompt_tokens + response_tokens - 1
    if captured.shape != (expected, 48, 8) or not np.issubdtype(captured.dtype, np.integer):
        raise ValueError(f"Incomplete serving full-route capture: {captured.shape}; expected{expected}x48x8")
    if captured.min() < 0 or captured.max() >= 384:
        raise ValueError("Serving returned an out-of-range expert")
    if np.any(np.diff(np.sort(captured, axis=-1), axis=-1) == 0):
        raise ValueError("Serving capture has duplicate/sentinel expert IDs")
    # The final sampled token is never fed back into serving. Its model row
    # predicts no scored token and cannot affect earlier causal outputs.
    return np.concatenate((captured, captured[-1:]), axis=0).astype(np.int16)
