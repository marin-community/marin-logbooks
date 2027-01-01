# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the fixed H3-orth hook to a vLLM worker before its first profile or graph capture."""

import logging
from types import MethodType

from marinskyrl.h3_orth_contract import H3_ORTH_METADATA_PATH
from torch import Tensor
from vllm.model_executor.models.grugmoe import GrugMoeDecoderLayer, GrugMoeForCausalLM
from vllm.v1.worker.gpu_worker import Worker

from skyrl_train.models.grug_h3_orth import (
    HookSpec,
    LoopProbe,
    SparseClamp,
    load_sidecar,
    scale_attention_heads,
)


logger = logging.getLogger(__name__)


def _apply_scaled_xsa(attention, hidden_states: Tensor, attention_out: Tensor, value: Tensor) -> Tensor:
    result = attention.h3_native_xsa(hidden_states, attention_out, value)
    return scale_attention_heads(result, attention.h3_head_scale)


def _bind_layer(
    layer: GrugMoeDecoderLayer, index: int, spec: HookSpec, arrays: dict, latch: list[Tensor | None]
) -> None:
    native_forward = layer.forward
    device = next(layer.parameters()).device
    layer.h3_head_probe = (
        LoopProbe(arrays, f"f2_L{index}_", device, head_scaling=True) if index in spec.head_layers else None
    )
    if layer.h3_head_probe is not None:
        layer.self_attn.h3_native_xsa = layer.self_attn.apply_xsa
        layer.self_attn.apply_xsa = MethodType(_apply_scaled_xsa, layer.self_attn)
    layer.h3_latch_probe = LoopProbe(arrays, "f1_latch_", device) if index == spec.latch_layer else None
    layer.h3_clamp = SparseClamp(arrays, index, device) if index in spec.clamp_layers else None

    def forward(self, positions: Tensor, hidden_states: Tensor) -> Tensor:
        head_probe = self.h3_head_probe
        position_gate = spec.position_gate(positions)
        if self.h3_latch_probe is not None and spec.latch_on_input:
            latch[0] = self.h3_latch_probe(hidden_states, position_gate)
        if head_probe is None:
            output = native_forward(positions, hidden_states)
        else:
            self.self_attn.h3_head_scale = head_probe.head_scale(hidden_states, position_gate)
            try:
                output = native_forward(positions, hidden_states)
            finally:
                self.self_attn.h3_head_scale = None
        if self.h3_latch_probe is not None and not spec.latch_on_input:
            latch[0] = self.h3_latch_probe(output, position_gate)
        if self.h3_clamp is not None:
            gate = latch[0]
            if gate is None:
                raise RuntimeError("H3-orth clamp received no gate from its latch layer")
            output = self.h3_clamp(output, gate)
            if index == spec.final_layer:
                latch[0] = None
        return output

    layer.forward = MethodType(forward, layer)


class H3OrthWorker(Worker):
    """Run the same frozen residual intervention as the Megatron policy."""

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        parallel = self.vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("H3-orth rollout serving requires TP1 and PP1")
        spec, arrays = load_sidecar(self.vllm_config.additional_config[H3_ORTH_METADATA_PATH])
        super().load_model(load_dummy_weights=load_dummy_weights)
        model = self.model_runner.get_model()
        if not isinstance(model, GrugMoeForCausalLM):
            raise TypeError("H3-orth requires the native vLLM Grug MoE model")
        latch: list[Tensor | None] = [None]
        for index in sorted({*spec.head_layers, *spec.clamp_layers}):
            layer = model.model.layers[index]
            if not isinstance(layer, GrugMoeDecoderLayer):
                raise TypeError(f"H3-orth could not bind Grug layer {index}")
            _bind_layer(layer, index, spec, arrays, latch)
        logger.info("Loaded frozen H3-orth probes %s and clamps %s", spec.head_layers, spec.clamp_layers)
