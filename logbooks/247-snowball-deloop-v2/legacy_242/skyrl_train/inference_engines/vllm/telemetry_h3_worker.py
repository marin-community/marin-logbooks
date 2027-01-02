# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe telemetry subclass of the #242 H3OrthWorker for post-mortem diagnostics.

Preserves the exact #242 forward math while accumulating branchless, static-shape GPU
counters (gate probabilities, firing rates, SAE clamp magnitudes, and xsa/layer call counts)
inside compiled/CUDA-graphed forward passes. A lightweight daemon thread watches
``$H3_TELEMETRY_DIR/cmd.json`` between quiescent request batches to snapshot and zero
the GPU counters in-place (preserving buffer addresses for CUDA graphs).
"""

from __future__ import annotations

import inspect
import json
import os
import threading
import time
from pathlib import Path
from types import MethodType
from typing import Any

import torch
from marinskyrl.h3_orth_contract import H3_ORTH_METADATA_PATH
from skyrl_train.models.grug_h3_orth import (
    HookSpec,
    LoopProbe,
    SparseClamp,
    load_sidecar,
    scale_attention_heads,
)
from torch import Tensor
from vllm.model_executor.models.grugmoe import GrugMoeAttention, GrugMoeDecoderLayer, GrugMoeForCausalLM
from vllm.v1.worker.gpu_worker import Worker


def _telemetry_scaled_xsa(attention: Any, hidden_states: Tensor, attention_out: Tensor, value: Tensor) -> Tensor:
    result = attention.h3_native_xsa(hidden_states, attention_out, value)
    attention.h3_xsa_calls.add_(1)
    scale = attention.h3_head_scale
    attention.h3_xsa_max_abs_delta.copy_(
        torch.maximum(attention.h3_xsa_max_abs_delta, (scale - 1.0).abs().max().to(torch.float32))
    )
    return scale_attention_heads(result, scale)


def _bind_telemetry_layer(
    layer: GrugMoeDecoderLayer,
    index: int,
    spec: HookSpec,
    arrays: dict[str, Any],
    latch: list[Tensor | None],
    stats: dict[str, dict[str, Tensor]],
) -> None:
    native_forward = layer.forward
    device = next(layer.parameters()).device
    layer_stats: dict[str, Tensor] = {
        "fwd_calls": torch.zeros((), dtype=torch.int64, device=device),
        "tokens": torch.zeros((), dtype=torch.int64, device=device),
        "pg_ge_half_tokens": torch.zeros((), dtype=torch.int64, device=device),
        "pg_gt_zero_tokens": torch.zeros((), dtype=torch.int64, device=device),
    }

    layer.h3_head_probe = (
        LoopProbe(arrays, f"f2_L{index}_", device, head_scaling=True) if index in spec.head_layers else None
    )
    if layer.h3_head_probe is not None:
        layer.self_attn.h3_native_xsa = layer.self_attn.apply_xsa
        layer.self_attn.h3_xsa_calls = torch.zeros((), dtype=torch.int64, device=device)
        layer.self_attn.h3_xsa_max_abs_delta = torch.zeros((), dtype=torch.float32, device=device)
        layer.self_attn.apply_xsa = MethodType(_telemetry_scaled_xsa, layer.self_attn)
        layer_stats["xsa_calls"] = layer.self_attn.h3_xsa_calls
        layer_stats["xsa_max_abs_delta"] = layer.self_attn.h3_xsa_max_abs_delta
        layer_stats["f2_raw_p_sum"] = torch.zeros((), dtype=torch.float64, device=device)
        layer_stats["f2_raw_fire05"] = torch.zeros((), dtype=torch.int64, device=device)
        layer_stats["f2_gated_p_sum"] = torch.zeros((), dtype=torch.float64, device=device)
        layer_stats["f2_gated_fire05"] = torch.zeros((), dtype=torch.int64, device=device)
        layer_stats["f2_gated_fire01"] = torch.zeros((), dtype=torch.int64, device=device)
        layer_stats["f2_gated_max_p"] = torch.zeros((), dtype=torch.float32, device=device)

    layer.h3_latch_probe = LoopProbe(arrays, "f1_latch_", device) if index == spec.latch_layer else None
    if layer.h3_latch_probe is not None:
        layer_stats["latch_raw_p_sum"] = torch.zeros((), dtype=torch.float64, device=device)
        layer_stats["latch_raw_fire05"] = torch.zeros((), dtype=torch.int64, device=device)
        layer_stats["latch_gated_p_sum"] = torch.zeros((), dtype=torch.float64, device=device)
        layer_stats["latch_gated_fire05"] = torch.zeros((), dtype=torch.int64, device=device)
        layer_stats["latch_gated_fire01"] = torch.zeros((), dtype=torch.int64, device=device)
        layer_stats["latch_gated_max_p"] = torch.zeros((), dtype=torch.float32, device=device)

    layer.h3_clamp = SparseClamp(arrays, index, device) if index in spec.clamp_layers else None
    if layer.h3_clamp is not None:
        layer_stats["clamp_nonzero_tokens"] = torch.zeros((), dtype=torch.int64, device=device)
        layer_stats["clamp_rel_norm_sum"] = torch.zeros((), dtype=torch.float64, device=device)
        layer_stats["clamp_rel_norm_max"] = torch.zeros((), dtype=torch.float32, device=device)
        layer_stats["clamp_abs_norm_sum"] = torch.zeros((), dtype=torch.float64, device=device)
        layer_stats["clamp_h_norm_sum"] = torch.zeros((), dtype=torch.float64, device=device)

    stats[f"L{index:02d}"] = layer_stats

    def forward(self: Any, positions: Tensor, hidden_states: Tensor) -> Tensor:
        head_probe = self.h3_head_probe
        position_gate = spec.position_gate(positions)
        layer_stats["fwd_calls"].add_(1)
        layer_stats["tokens"].add_(positions.numel())
        if position_gate is not None:
            layer_stats["pg_ge_half_tokens"].add_((position_gate >= 0.5).sum())
            layer_stats["pg_gt_zero_tokens"].add_((position_gate > 0.0).sum())

        if self.h3_latch_probe is not None and spec.latch_on_input:
            raw_lp = self.h3_latch_probe(hidden_states, None)
            gated_lp = raw_lp if position_gate is None else raw_lp * position_gate
            latch[0] = gated_lp
            layer_stats["latch_raw_p_sum"].add_(raw_lp.sum(dtype=torch.float64))
            layer_stats["latch_raw_fire05"].add_((raw_lp >= 0.5).sum())
            layer_stats["latch_gated_p_sum"].add_(gated_lp.sum(dtype=torch.float64))
            layer_stats["latch_gated_fire05"].add_((gated_lp >= 0.5).sum())
            layer_stats["latch_gated_fire01"].add_((gated_lp >= 0.1).sum())
            layer_stats["latch_gated_max_p"].copy_(
                torch.maximum(layer_stats["latch_gated_max_p"], gated_lp.max().to(torch.float32))
            )

        if head_probe is None:
            output = native_forward(positions, hidden_states)
        else:
            raw_p = head_probe(hidden_states, None)
            gated_p = raw_p if position_gate is None else raw_p * position_gate
            layer_stats["f2_raw_p_sum"].add_(raw_p.sum(dtype=torch.float64))
            layer_stats["f2_raw_fire05"].add_((raw_p >= 0.5).sum())
            layer_stats["f2_gated_p_sum"].add_(gated_p.sum(dtype=torch.float64))
            layer_stats["f2_gated_fire05"].add_((gated_p >= 0.5).sum())
            layer_stats["f2_gated_fire01"].add_((gated_p >= 0.1).sum())
            layer_stats["f2_gated_max_p"].copy_(
                torch.maximum(layer_stats["f2_gated_max_p"], gated_p.max().to(torch.float32))
            )
            self.self_attn.h3_head_scale = 1.0 + gated_p.unsqueeze(-1) * head_probe.delta_scale[:, None]
            try:
                output = native_forward(positions, hidden_states)
            finally:
                self.self_attn.h3_head_scale = None

        if self.h3_latch_probe is not None and not spec.latch_on_input:
            raw_lp = self.h3_latch_probe(output, None)
            gated_lp = raw_lp if position_gate is None else raw_lp * position_gate
            latch[0] = gated_lp
            layer_stats["latch_raw_p_sum"].add_(raw_lp.sum(dtype=torch.float64))
            layer_stats["latch_raw_fire05"].add_((raw_lp >= 0.5).sum())
            layer_stats["latch_gated_p_sum"].add_(gated_lp.sum(dtype=torch.float64))
            layer_stats["latch_gated_fire05"].add_((gated_lp >= 0.5).sum())
            layer_stats["latch_gated_fire01"].add_((gated_lp >= 0.1).sum())
            layer_stats["latch_gated_max_p"].copy_(
                torch.maximum(layer_stats["latch_gated_max_p"], gated_lp.max().to(torch.float32))
            )

        if self.h3_clamp is not None:
            gate = latch[0]
            if gate is None:
                raise RuntimeError("H3-orth clamp received no gate from its latch layer")
            clamped = self.h3_clamp(output, gate)
            delta = (output - clamped).float()
            d_norm = delta.norm(dim=-1)
            h_norm = output.float().norm(dim=-1).clamp_min(1e-6)
            rel = d_norm / h_norm
            layer_stats["clamp_nonzero_tokens"].add_((d_norm > 1e-6).sum())
            layer_stats["clamp_rel_norm_sum"].add_(rel.sum(dtype=torch.float64))
            layer_stats["clamp_rel_norm_max"].copy_(
                torch.maximum(layer_stats["clamp_rel_norm_max"], rel.max().to(torch.float32))
            )
            layer_stats["clamp_abs_norm_sum"].add_(d_norm.sum(dtype=torch.float64))
            layer_stats["clamp_h_norm_sum"].add_(h_norm.sum(dtype=torch.float64))
            output = clamped
            if index == spec.final_layer:
                latch[0] = None
        return output

    layer.forward = MethodType(forward, layer)


class TelemetryH3OrthWorker(Worker):
    """Same frozen residual intervention as H3OrthWorker with static-shape GPU telemetry."""

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        parallel = self.vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("H3-orth rollout serving requires TP1 and PP1")
        spec, arrays = load_sidecar(self.vllm_config.additional_config[H3_ORTH_METADATA_PATH])
        super().load_model(load_dummy_weights=load_dummy_weights)
        model = self.model_runner.get_model()
        if not isinstance(model, GrugMoeForCausalLM):
            raise TypeError("H3-orth requires the native vLLM Grug MoE model")
        self._h3_stats: dict[str, dict[str, Tensor]] = {}
        latch: list[Tensor | None] = [None]
        for index in sorted({*spec.head_layers, *spec.clamp_layers}):
            layer = model.model.layers[index]
            if not isinstance(layer, GrugMoeDecoderLayer):
                raise TypeError(f"H3-orth could not bind Grug layer {index}")
            _bind_telemetry_layer(layer, index, spec, arrays, latch, self._h3_stats)

        dump_dir = Path(os.environ.get("H3_TELEMETRY_DIR", "/tmp/h3_telemetry"))
        dump_dir.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        device = next(model.parameters()).device

        # Register worker PID
        (dump_dir / f"worker_{pid}.ready").write_text(str(pid))

        # Save GrugMoeAttention / GrugMoeDecoderLayer source once for post-mortem audit
        src_marker = dump_dir / "grugmoe_sources.json"
        if not src_marker.exists():
            try:
                src_marker.write_text(
                    json.dumps(
                        {
                            "attn_forward": inspect.getsource(GrugMoeAttention.forward),
                            "attn_apply_xsa": inspect.getsource(GrugMoeAttention.apply_xsa),
                            "layer_forward": inspect.getsource(GrugMoeDecoderLayer.forward),
                            "model_forward": inspect.getsource(model.model.forward),
                            "use_xsa_L19": getattr(model.model.layers[19].self_attn, "use_xsa", "MISSING"),
                            "attn_attrs_L19": sorted(
                                k for k in vars(model.model.layers[19].self_attn) if "xsa" in k or "gate" in k
                            ),
                        },
                        indent=2,
                    )
                )
            except Exception as exc:
                src_marker.write_text(json.dumps({"error": repr(exc)}))

        def _watcher() -> None:
            last_seq = 0
            cmd_path = dump_dir / "cmd.json"
            while True:
                time.sleep(0.1)
                if not cmd_path.exists():
                    continue
                try:
                    cmd = json.loads(cmd_path.read_text())
                except Exception:
                    continue
                seq = int(cmd.get("seq", 0))
                if seq <= last_seq:
                    continue
                last_seq = seq
                label = str(cmd.get("label", f"seq{seq}"))
                action = str(cmd.get("action", "snapshot_and_zero"))
                torch.cuda.synchronize(device)
                if action in ("snapshot", "snapshot_and_zero"):
                    out: dict[str, dict[str, float | int]] = {}
                    for lk, metrics in self._h3_stats.items():
                        out[lk] = {
                            mk: int(t.item()) if t.dtype == torch.int64 else float(t.item())
                            for mk, t in metrics.items()
                        }
                    (dump_dir / f"snap_{label}_pid_{pid}.json").write_text(json.dumps(out, indent=2))
                if action in ("zero", "snapshot_and_zero"):
                    for metrics in self._h3_stats.values():
                        for t in metrics.values():
                            t.zero_()
                (dump_dir / f"ack_{seq}_pid_{pid}.ok").write_text("ok")

        thread = threading.Thread(target=_watcher, name="h3-telemetry-watcher", daemon=True)
        thread.start()
        print(
            f"[TelemetryH3OrthWorker] pid={pid} bound head_layers={spec.head_layers} "
            f"clamp_layers={spec.clamp_layers} dump_dir={dump_dir}",
            flush=True,
        )
