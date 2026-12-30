# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Named vLLM worker hook for transferring local Snowball projections."""

import torch
from safetensors.torch import load_file


class ProjectionTransfer:
    @torch.no_grad()
    def load_prl_projections(self, path: str) -> list[str]:
        """Validate every local projection against the updated weights before decoding again."""
        model = self.model_runner.model
        weights = load_file(path)
        loaded = model.load_weights(weights.items())
        parameters = dict(model.named_parameters())
        for name in loaded:
            if not torch.equal(parameters[name].cpu(), weights[name]):
                raise RuntimeError(f"Transfer changed values for {name}")
        return sorted(loaded)
