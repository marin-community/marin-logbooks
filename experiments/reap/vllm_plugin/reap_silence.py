# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""vLLM plugin that switches off the routed experts of chosen layers, to measure what they are worth.

It zeroes the layer's ``latent_up_proj`` after loading, so the experts still run but add nothing.
"""

import os

LAYERS_ENV = "REAP_SILENCE_LAYERS"
MARKER = "REAP silenced routed experts in layers"


def silence(model, layers: list[int]) -> None:
    for layer in layers:
        model.model.layers[layer].mlp.latent_up_proj.weight.data.zero_()
    print(MARKER, layers, flush=True)


def register() -> None:
    """Silence the layers named in the environment. vLLM calls this once in every process it starts."""
    if not os.environ.get(LAYERS_ENV):
        return
    # vLLM is importable only inside the server's own environment.
    from vllm.model_executor.models import grugmoe  # noqa: PLC0415

    layers = [int(layer) for layer in os.environ[LAYERS_ENV].split(",")]
    load = grugmoe.GrugMoeForCausalLM.load_weights

    def load_weights(self, weights):
        loaded = load(self, weights)
        silence(self, layers)
        return loaded

    grugmoe.GrugMoeForCausalLM.load_weights = load_weights
