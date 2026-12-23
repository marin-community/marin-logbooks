# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced, text-only Qwen3.5 Base references for Mochiko."""

from collections.abc import Iterator

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

_REVISIONS = {
    "0.8B": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "2B": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
    "9B": "68c46c4b3498877f3ef123c856ecfde50c39f404",
}
_PROJECTION_CHUNK = 512


class QwenScorer:
    """Score the same raw targets as Mochiko with Qwen's own tokenizer."""

    def __init__(self, size: str, *, device: str = "cuda"):
        revision = _REVISIONS[size]
        repo = f"Qwen/Qwen3.5-{size}-Base"
        self.checkpoint = f"{repo}@{revision}"
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        # Preserve the exact UTF-8 strings, including decomposed accents in PG19.
        self.tokenizer.backend_tokenizer.normalizer = None
        model = Qwen3_5ForCausalLM.from_pretrained(
            repo, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        self.model = model.to(device).eval()

    def _score_chunks(
        self, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        device = self.model.device
        ids = torch.as_tensor(tokens[:, : positions.max() + 1], dtype=torch.long, device=device)
        indices = torch.as_tensor(positions, dtype=torch.long, device=device)
        labels = torch.as_tensor(targets, dtype=torch.long, device=device).flatten()

        # Causal attention and convolution keep right padding invisible to all preceding scores.
        hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state
        rows = torch.arange(ids.shape[0], device=device)[:, None]
        selected = hidden[rows, indices].flatten(0, 1)
        # Each FP32 logit vector is nearly a megabyte, even after omitting all prompt tokens.
        weight = self.model.lm_head.weight
        for start in range(0, len(labels), _PROJECTION_CHUNK):
            chunk = slice(start, start + _PROJECTION_CHUNK)
            if selected.is_cuda:
                logits = torch.mm(selected[chunk], weight.T, out_dtype=torch.float32)
            else:
                logits = F.linear(selected[chunk].float(), weight.float())
            yield -F.cross_entropy(logits, labels[chunk], reduction="none"), logits

    @torch.inference_mode()
    def score(self, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Return natural log probabilities at per-row logit indices in a right-padded batch."""
        scores = [values for values, _ in self._score_chunks(tokens, positions, targets)]
        return torch.cat(scores).reshape(targets.shape).cpu().numpy()

    @torch.inference_mode()
    def score_greedy(
        self, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return log probabilities and greedy next-token IDs at the requested positions."""
        scores, predictions = [], []
        for values, logits in self._score_chunks(tokens, positions, targets):
            scores.append(values)
            predictions.append(logits.argmax(dim=-1))
        return (
            torch.cat(scores).reshape(targets.shape).cpu().numpy(),
            torch.cat(predictions).reshape(targets.shape).cpu().numpy(),
        )
