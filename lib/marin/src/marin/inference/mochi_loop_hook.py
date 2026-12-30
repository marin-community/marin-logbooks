# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""CUDA-graph-safe runtime inference hook for Mochi SFT2 (Arms F1 & F2 in logbooks#203).

100% self-contained (stdlib + numpy + torch + vllm only) so it runs cleanly inside
Marin's isolated uvx vLLM worker environment across all DP=16 / EP=16 worker processes.

Supports two branchless, static-shape, torch.compile / FULL_AND_PIECEWISE CUDA-graph-safe
interventions configured by an .npz file referenced by MOCHI_LOOP_HOOK_FILE:
  - F2 (probe-gated conditional head scaling): evaluates a per-token linear probe on the
    residual entering layer L, computes p = sigmoid((h @ w + b) * sharpness), and scales
    per-head attention outputs right before o_proj by (1 + p * delta_scale). When p == 0,
    output is bit-for-bit unmodified Mochi SFT2.
  - F1 (SAE / transcoder feature clamping): evaluates a sparse subset of K loop features
    on layer L's output residual h via JumpReLU z = where(z_pre > thresh, z_pre, 0), and
    subtracts (z * alpha) @ W_dec^T (optionally gated by an F2 probe).
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import sys
from pathlib import Path
from typing import Any

_INSTALLED = False
_PATCHED_MODULE = False


def _load_hook_spec(path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np

    with np.load(path, allow_pickle=False) as npz:
        spec = json.loads(str(npz["spec_json"].item()))
        arrays = {k: npz[k].copy() for k in npz.files if k != "spec_json"}
    return spec, arrays


def _patch_grugmoe_module(mod: Any, hook_path: str) -> None:
    global _PATCHED_MODULE
    if _PATCHED_MODULE:
        return
    _PATCHED_MODULE = True

    import torch
    import torch.nn.functional as F

    spec, arrays = _load_hook_spec(hook_path)
    f2_layers = set(int(x) for x in spec.get("f2_layers", []))
    f1_layers = set(int(x) for x in spec.get("f1_layers", []))
    f1_attn_layers = set(int(x) for x in spec.get("f1_attn_layers", []))
    f1_kvg0_layers = set(int(x) for x in spec.get("f1_kvg0_layers", []))
    static_layers = set(int(x) for x in spec.get("static_layers", []))
    baked_static_layers = set(int(x) for x in spec.get("baked_static_layers", []))
    f1_latch_layer = int(spec["f1_latch_layer"]) if spec.get("f1_latch_layer") is not None else -1
    f1_latch_on_input = bool(spec.get("f1_latch_on_input", True))
    pos_gate_start = float(spec["pos_gate_start"]) if spec.get("pos_gate_start") is not None else -1.0
    pos_gate_end = float(spec["pos_gate_end"]) if spec.get("pos_gate_end") is not None else pos_gate_start
    has_pos_gate = pos_gate_start >= 0.0
    pos_gate_span = max(1.0, pos_gate_end - pos_gate_start)
    latched_consumers = [
        L
        for L in f1_layers
        if (f"f1_L{L}_use_latched_gate" in arrays and bool(int(arrays[f"f1_L{L}_use_latched_gate"].item())))
    ]
    max_latched_layer = max(latched_consumers) if latched_consumers else -1
    hook_name = str(spec.get("name", Path(hook_path).stem))
    shared_latched_gp: list[torch.Tensor | None] = [None]

    GrugMoeAttention = mod.GrugMoeAttention
    GrugMoeDecoderLayer = mod.GrugMoeDecoderLayer
    _rms_norm = mod._rms_norm
    _align_kv_heads = mod._align_kv_heads
    _log_scaling_factor = mod._log_scaling_factor

    orig_attn_forward = GrugMoeAttention.forward
    orig_layer_init = GrugMoeDecoderLayer.__init__
    orig_layer_forward = GrugMoeDecoderLayer.forward

    def _apply_jrelu_sae(
        x_t: torch.Tensor,
        w_enc: torch.Tensor,
        b_enc: torch.Tensor,
        w_dec: torch.Tensor,
        b_dec: torch.Tensor,
        thresh: torch.Tensor,
        alpha: torch.Tensor,
        unit_rms: bool,
        norm_cap: float = 0.0,
        gate_x: torch.Tensor | None = None,
        gate_w: torch.Tensor | None = None,
        gate_b: torch.Tensor | None = None,
        gate_sharp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_f = x_t.float()
        if unit_rms:
            rms = (x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            x_in = x_f / rms
        else:
            rms = None
            x_in = x_f
        z_pre = F.linear(x_in - b_dec, w_enc, b_enc)
        z = torch.where(z_pre > thresh, z_pre, torch.zeros_like(z_pre))
        if gate_x is not None and gate_w is not None and gate_b is not None and gate_sharp is not None:
            gp = torch.sigmoid(F.linear(gate_x.float(), gate_w, gate_b) * gate_sharp)
            z = z * gp
        delta = F.linear(z * alpha, w_dec)
        if rms is not None:
            delta = delta * rms
        if norm_cap > 0.0:
            ok = x_f.norm(dim=-1, keepdim=True) <= norm_cap
            delta = torch.where(ok, delta, torch.zeros_like(delta))
        return x_t - delta.to(x_t.dtype)

    def patched_attn_forward(
        self: Any,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        loop_gate_p: torch.Tensor | None = None,
        loop_delta_scale: torch.Tensor | None = None,
        static_head_scale: torch.Tensor | None = None,
        baked_static_inv_scale: torch.Tensor | None = None,
        kvg0_sae: dict[str, Any] | None = None,
        attn_out_sae: dict[str, Any] | None = None,
        gate_resid_in: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            (loop_gate_p is None or loop_delta_scale is None)
            and static_head_scale is None
            and baked_static_inv_scale is None
            and kvg0_sae is None
            and attn_out_sae is None
        ):
            return orig_attn_forward(self, positions, hidden_states)

        q, _ = self.q_proj(hidden_states)
        k, _ = self.k_proj(hidden_states)
        v, _ = self.v_proj(hidden_states)
        if self.sconv_k is not None:
            k = self.sconv_k(k)

        num_tokens = hidden_states.shape[0]
        q = _rms_norm(q.view(num_tokens, self.cfg.num_heads, self.head_dim))
        k = k.view(num_tokens, self.cfg.num_kv_heads, self.head_dim)
        v = v.view(num_tokens, self.cfg.num_kv_heads, self.head_dim)
        if self.logical_kv_heads != self.cfg.num_kv_heads:
            k = _align_kv_heads(k[:, : self.logical_kv_heads], self.cfg.num_kv_heads)
            v = _align_kv_heads(v[:, : self.logical_kv_heads], self.cfg.num_kv_heads)
        k = _rms_norm(k)
        q = q.reshape(num_tokens, self.q_size)
        k = k.reshape(num_tokens, self.kv_size)
        v = v.reshape(num_tokens, self.kv_size)
        if self.use_rope:
            q, k = self.rotary_emb(positions, q, k)
        q = q * self.cfg.qk_mult * self.qk_mult_scale
        if self.log_scaling:
            factor = _log_scaling_factor(positions + 1, self.cfg)
            q = (
                q.view(num_tokens, self.cfg.num_heads, self.head_dim)
                * factor.to(q.dtype)[:, None, None]
            ).reshape(num_tokens, self.q_size)

        attn_output = self.attn(q, k, v)
        attn_output = self.apply_xsa(hidden_states, attn_output, v)
        # Branchless per-head scaling right before o_proj (100% CUDA-graph-safe)
        if (
            static_head_scale is not None
            or baked_static_inv_scale is not None
            or (loop_gate_p is not None and loop_delta_scale is not None)
        ):
            if baked_static_inv_scale is not None and has_pos_gate:
                # Weights have s_static baked in; for pg=0 scale by 1/s_static (-> 1.0x orig), for pg=1 scale by 1.0 (-> s_static)
                pg_h = ((positions.float() - pos_gate_start) / pos_gate_span).clamp(0.0, 1.0).view(-1, 1, 1)
                eff_static = baked_static_inv_scale + pg_h * (1.0 - baked_static_inv_scale)
            elif static_head_scale is not None and has_pos_gate:
                pg_h = ((positions.float() - pos_gate_start) / pos_gate_span).clamp(0.0, 1.0).view(-1, 1, 1)
                eff_static = 1.0 + pg_h * (static_head_scale - 1.0)
            else:
                eff_static = static_head_scale
            if eff_static is not None and loop_gate_p is not None and loop_delta_scale is not None:
                eff_scale = eff_static + loop_gate_p.unsqueeze(-1) * loop_delta_scale  # [T, num_heads, 1]
            elif eff_static is not None:
                eff_scale = eff_static  # [1 or T, num_heads, 1]
            else:
                assert loop_gate_p is not None and loop_delta_scale is not None
                eff_scale = 1.0 + loop_gate_p.unsqueeze(-1) * loop_delta_scale  # [T, num_heads, 1]
            attn_output = (
                attn_output.view(num_tokens, self.cfg.num_heads, self.head_dim)
                * eff_scale.to(attn_output.dtype)
            ).reshape(num_tokens, self.q_size)
        if kvg0_sae is not None:
            kv_dim = kvg0_sae["b_dec"].shape[0]
            kv_new = _apply_jrelu_sae(
                attn_output[:, :kv_dim],
                kvg0_sae["w_enc"],
                kvg0_sae["b_enc"],
                kvg0_sae["w_dec"],
                kvg0_sae["b_dec"],
                kvg0_sae["thresh"],
                kvg0_sae["alpha"],
                kvg0_sae["unit_rms"],
                gate_x=gate_resid_in if kvg0_sae.get("gate_w") is not None else None,
                gate_w=kvg0_sae.get("gate_w"),
                gate_b=kvg0_sae.get("gate_b"),
                gate_sharp=kvg0_sae.get("gate_sharp"),
            )
            attn_output = torch.cat([kv_new, attn_output[:, kv_dim:]], dim=-1)
        output, _ = self.o_proj(attn_output)
        if attn_out_sae is not None:
            output = _apply_jrelu_sae(
                output,
                attn_out_sae["w_enc"],
                attn_out_sae["b_enc"],
                attn_out_sae["w_dec"],
                attn_out_sae["b_dec"],
                attn_out_sae["thresh"],
                attn_out_sae["alpha"],
                attn_out_sae["unit_rms"],
                gate_x=gate_resid_in if attn_out_sae.get("gate_w") is not None else None,
                gate_w=attn_out_sae.get("gate_w"),
                gate_b=attn_out_sae.get("gate_b"),
                gate_sharp=attn_out_sae.get("gate_sharp"),
            )
        return output

    def patched_layer_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_layer_init(self, *args, **kwargs)
        # Extract layer_index (4th positional arg, keyword arg, or trailing prefix index)
        layer_idx = kwargs.get("layer_index")
        if layer_idx is None:
            if len(args) > 3:
                layer_idx = args[3]
            elif "prefix" in kwargs and str(kwargs["prefix"]).rsplit(".", 1)[-1].isdigit():
                layer_idx = int(str(kwargs["prefix"]).rsplit(".", 1)[-1])
            else:
                layer_idx = 0
        layer_idx = int(layer_idx)

        self._mlh_has_f2 = layer_idx in f2_layers
        self._mlh_has_f1 = layer_idx in f1_layers
        self._mlh_has_f1_attn = layer_idx in f1_attn_layers
        self._mlh_has_f1_kvg0 = layer_idx in f1_kvg0_layers
        self._mlh_has_static = layer_idx in static_layers
        self._mlh_has_baked_static = (layer_idx in baked_static_layers) and has_pos_gate
        self._mlh_is_latch = layer_idx == f1_latch_layer
        self._mlh_clear_latch = layer_idx == max_latched_layer
        self._mlh_has_f1_gate = False
        self._mlh_f1_gate_on_input = False
        self._mlh_f1_use_latched = False
        self._mlh_f1_unit_rms = False
        self._mlh_f1_norm_cap = 0.0
        self._mlh_f1_attn_cfg: dict[str, Any] | None = None
        self._mlh_f1_kvg0_cfg: dict[str, Any] | None = None

        if (
            not self._mlh_has_f2
            and not self._mlh_has_f1
            and not self._mlh_has_f1_attn
            and not self._mlh_has_f1_kvg0
            and not self._mlh_has_static
            and not self._mlh_has_baked_static
            and not self._mlh_is_latch
        ):
            return

        # vLLM instantiates GrugMoeDecoderLayer directly on the worker's CUDA device and never
        # calls model.to(device) afterwards; torch.from_numpy() always produces CPU tensors, so
        # place buffers explicitly on the layer's parameter device for torch.compile / CUDA graphs.
        dev = next(self.parameters()).device

        def _reg(name: str, arr: Any) -> None:
            self.register_buffer(name, torch.as_tensor(arr, dtype=torch.float32, device=dev), persistent=False)

        if self._mlh_has_static:
            _reg("_mlh_static_scale", arrays[f"static_L{layer_idx}_scale"])
        if self._mlh_has_baked_static:
            _reg("_mlh_baked_static_inv_scale", arrays[f"baked_static_L{layer_idx}_inv_scale"])

        if self._mlh_has_f2:
            pfx = f"f2_L{layer_idx}_"
            _reg("_mlh_f2_w", arrays[pfx + "w"])
            _reg("_mlh_f2_b", arrays[pfx + "b"])
            _reg("_mlh_f2_sharp", arrays[pfx + "sharpness"])
            _reg("_mlh_f2_delta", arrays[pfx + "delta_scale"])

        if self._mlh_is_latch:
            _reg("_mlh_latch_w", arrays["f1_latch_w"])
            _reg("_mlh_latch_b", arrays["f1_latch_b"])
            _reg("_mlh_latch_sharp", arrays["f1_latch_sharpness"])

        if self._mlh_has_f1:
            pfx = f"f1_L{layer_idx}_"
            _reg("_mlh_f1_w_enc", arrays[pfx + "w_enc"])
            _reg("_mlh_f1_b_enc", arrays[pfx + "b_enc"])
            _reg("_mlh_f1_w_dec", arrays[pfx + "w_dec"])
            _reg("_mlh_f1_b_dec", arrays[pfx + "b_dec"])
            _reg("_mlh_f1_thresh", arrays[pfx + "thresh"])
            _reg("_mlh_f1_alpha", arrays[pfx + "alpha"])
            self._mlh_f1_unit_rms = (
                bool(int(arrays[pfx + "unit_rms"].item())) if (pfx + "unit_rms") in arrays else False
            )
            self._mlh_f1_norm_cap = (
                float(arrays[pfx + "norm_cap"].item()) if (pfx + "norm_cap") in arrays else 0.0
            )
            self._mlh_f1_use_latched = (
                bool(int(arrays[pfx + "use_latched_gate"].item())) if (pfx + "use_latched_gate") in arrays else False
            )
            if (pfx + "gate_w") in arrays:
                self._mlh_has_f1_gate = True
                self._mlh_f1_gate_on_input = (
                    bool(int(arrays[pfx + "gate_on_input"].item())) if (pfx + "gate_on_input") in arrays else False
                )
                _reg("_mlh_f1_gate_w", arrays[pfx + "gate_w"])
                _reg("_mlh_f1_gate_b", arrays[pfx + "gate_b"])
                _reg("_mlh_f1_gate_sharp", arrays[pfx + "gate_sharpness"])

        def _load_sub_sae(tag: str) -> dict[str, Any]:
            pfx = f"{tag}_L{layer_idx}_"
            cfg_d: dict[str, Any] = {
                "w_enc": torch.as_tensor(arrays[pfx + "w_enc"], dtype=torch.float32, device=dev),
                "b_enc": torch.as_tensor(arrays[pfx + "b_enc"], dtype=torch.float32, device=dev),
                "w_dec": torch.as_tensor(arrays[pfx + "w_dec"], dtype=torch.float32, device=dev),
                "b_dec": torch.as_tensor(arrays[pfx + "b_dec"], dtype=torch.float32, device=dev),
                "thresh": torch.as_tensor(arrays[pfx + "thresh"], dtype=torch.float32, device=dev),
                "alpha": torch.as_tensor(arrays[pfx + "alpha"], dtype=torch.float32, device=dev),
                "unit_rms": bool(int(arrays[pfx + "unit_rms"].item())) if (pfx + "unit_rms") in arrays else False,
            }
            if (pfx + "gate_w") in arrays:
                cfg_d["gate_w"] = torch.as_tensor(arrays[pfx + "gate_w"], dtype=torch.float32, device=dev)
                cfg_d["gate_b"] = torch.as_tensor(arrays[pfx + "gate_b"], dtype=torch.float32, device=dev)
                cfg_d["gate_sharp"] = torch.as_tensor(arrays[pfx + "gate_sharpness"], dtype=torch.float32, device=dev)
            return cfg_d

        if self._mlh_has_f1_attn:
            self._mlh_f1_attn_cfg = _load_sub_sae("f1_attn")
        if self._mlh_has_f1_kvg0:
            self._mlh_f1_kvg0_cfg = _load_sub_sae("f1_kvg0")

    def patched_layer_forward(
        self: Any,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if (
            not self._mlh_has_f2
            and not self._mlh_has_f1
            and not self._mlh_has_f1_attn
            and not self._mlh_has_f1_kvg0
            and not self._mlh_has_static
            and not self._mlh_has_baked_static
            and not self._mlh_is_latch
        ):
            return orig_layer_forward(self, positions, hidden_states)

        hidden_in = hidden_states
        pos_gate_t: torch.Tensor | None = None
        if has_pos_gate:
            pos_gate_t = ((positions.float() - pos_gate_start) / pos_gate_span).clamp(0.0, 1.0).unsqueeze(-1)  # [T, 1]
        if self._mlh_is_latch and f1_latch_on_input:
            lgp = torch.sigmoid(
                F.linear(hidden_in.float(), self._mlh_latch_w, self._mlh_latch_b) * self._mlh_latch_sharp
            )
            shared_latched_gp[0] = (lgp * pos_gate_t) if pos_gate_t is not None else lgp
        if (
            self._mlh_has_f2
            or self._mlh_has_static
            or self._mlh_has_baked_static
            or self._mlh_has_f1_attn
            or self._mlh_has_f1_kvg0
        ):
            attn_in = self.attn_gated_norm(self.input_layernorm(hidden_states))
            static_s = self._mlh_static_scale if self._mlh_has_static else None
            baked_inv_s = self._mlh_baked_static_inv_scale if self._mlh_has_baked_static else None
            if self._mlh_has_f2:
                # Evaluate linear onset probe on incoming residual stream (layer L-1 output)
                logit = F.linear(hidden_in.float(), self._mlh_f2_w, self._mlh_f2_b)  # [T, 1]
                gate_p = torch.sigmoid(logit * self._mlh_f2_sharp)  # [T, 1] float32 in [0, 1]
                if pos_gate_t is not None:
                    gate_p = gate_p * pos_gate_t
                attn_out = self.self_attn(
                    positions,
                    attn_in,
                    loop_gate_p=gate_p,
                    loop_delta_scale=self._mlh_f2_delta,
                    static_head_scale=static_s,
                    baked_static_inv_scale=baked_inv_s,
                    kvg0_sae=self._mlh_f1_kvg0_cfg,
                    attn_out_sae=self._mlh_f1_attn_cfg,
                    gate_resid_in=hidden_in,
                )
            else:
                attn_out = self.self_attn(
                    positions,
                    attn_in,
                    static_head_scale=static_s,
                    baked_static_inv_scale=baked_inv_s,
                    kvg0_sae=self._mlh_f1_kvg0_cfg,
                    attn_out_sae=self._mlh_f1_attn_cfg,
                    gate_resid_in=hidden_in,
                )
            if self.sconv_attn is not None:
                attn_out = self.sconv_attn(attn_out)
            hidden_states = hidden_states + attn_out

            mlp_in = self.mlp_gated_norm(self.post_attention_layernorm(hidden_states))
            mlp_out = self.mlp(mlp_in)
            if self.shared_expert is not None:
                mlp_out = mlp_out + self.shared_expert(mlp_in)
            for shared_expert in self.shared_experts:
                mlp_out = mlp_out + shared_expert(mlp_in)
            if self.sconv_mlp is not None:
                mlp_out = self.sconv_mlp(mlp_out)
            out = hidden_states + mlp_out
        else:
            out = orig_layer_forward(self, positions, hidden_states)

        if self._mlh_is_latch and (not f1_latch_on_input):
            lgp = torch.sigmoid(
                F.linear(out.float(), self._mlh_latch_w, self._mlh_latch_b) * self._mlh_latch_sharp
            )
            shared_latched_gp[0] = (lgp * pos_gate_t) if pos_gate_t is not None else lgp

        if self._mlh_has_f1:
            # Branchless JumpReLU sparse loop-feature ablation on layer L output residual
            x_f = out.float()
            if self._mlh_f1_unit_rms:
                rms = (x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
                x_in = x_f / rms
            else:
                rms = None
                x_in = x_f
            x_c = x_in - self._mlh_f1_b_dec
            z_pre = F.linear(x_c, self._mlh_f1_w_enc, self._mlh_f1_b_enc)  # [T, K]
            z = torch.where(z_pre > self._mlh_f1_thresh, z_pre, torch.zeros_like(z_pre))  # [T, K]
            if self._mlh_f1_use_latched:
                gp = shared_latched_gp[0]
                if gp is not None:
                    z = z * gp
                if self._mlh_clear_latch:
                    shared_latched_gp[0] = None
            elif self._mlh_has_f1_gate:
                gate_x = hidden_in.float() if self._mlh_f1_gate_on_input else x_f
                gp = torch.sigmoid(F.linear(gate_x, self._mlh_f1_gate_w, self._mlh_f1_gate_b) * self._mlh_f1_gate_sharp)
                if pos_gate_t is not None:
                    gp = gp * pos_gate_t
                z = z * gp
            elif pos_gate_t is not None:
                z = z * pos_gate_t
            delta = F.linear(z * self._mlh_f1_alpha, self._mlh_f1_w_dec)
            if rms is not None:
                delta = delta * rms
            if self._mlh_f1_norm_cap > 0.0:
                ok = x_f.norm(dim=-1, keepdim=True) <= self._mlh_f1_norm_cap
                delta = torch.where(ok, delta, torch.zeros_like(delta))
            out = out - delta.to(out.dtype)

        return out

    GrugMoeAttention.forward = patched_attn_forward
    GrugMoeDecoderLayer.__init__ = patched_layer_init
    GrugMoeDecoderLayer.forward = patched_layer_forward
    print(
        f"[mochi_loop_hook] Activated {hook_name!r} on GrugMoeDecoderLayer "
        f"(static_layers={sorted(static_layers)}, baked_static_layers={sorted(baked_static_layers)}, "
        f"f2_layers={sorted(f2_layers)}, f1_layers={sorted(f1_layers)}, "
        f"f1_attn_layers={sorted(f1_attn_layers)}, f1_kvg0_layers={sorted(f1_kvg0_layers)}, "
        f"pos_gate={f'[{pos_gate_start:.0f},{pos_gate_end:.0f}]' if has_pos_gate else 'off'}, pid={os.getpid()})",
        flush=True,
    )


class _GrugMoePostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any, hook_path: str) -> None:
        self._orig_loader = orig_loader
        self._hook_path = hook_path

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._orig_loader, "create_module"):
            return self._orig_loader.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._orig_loader.exec_module(module)
        _patch_grugmoe_module(module, self._hook_path)


class _GrugMoePostImportFinder(importlib.abc.MetaPathFinder):
    TARGET = "vllm.model_executor.models.grugmoe"

    def __init__(self, hook_path: str) -> None:
        self._hook_path = hook_path
        self._in_find = False

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname != self.TARGET or self._in_find:
            return None
        self._in_find = True
        try:
            spec = importlib.util.find_spec(fullname)
            if spec is not None and spec.loader is not None:
                spec.loader = _GrugMoePostImportLoader(spec.loader, self._hook_path)
            return spec
        finally:
            self._in_find = False


def install_from_env() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    hook_path = os.environ.get("MOCHI_LOOP_HOOK_FILE", "").strip()
    if not hook_path or not os.path.isfile(hook_path):
        return
    _INSTALLED = True
    if "vllm.model_executor.models.grugmoe" in sys.modules:
        _patch_grugmoe_module(sys.modules["vllm.model_executor.models.grugmoe"], hook_path)
    else:
        sys.meta_path.insert(0, _GrugMoePostImportFinder(hook_path))
