# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Frozen token-local H3-orth operations shared by training and rollout serving."""

import io
import json
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
from marinskyrl.h3_orth_contract import H3_ORTH_EXPORT_MANIFEST, H3_ORTH_SIDECAR
from torch import Tensor, nn
from torch.nn import functional as F

@dataclass(frozen=True)
class HookSpec:
    """The layers and position gate declared by a frozen Grug export."""

    head_layers: tuple[int, ...]
    latch_layer: int
    final_layer: int
    latch_on_input: bool
    position_start: float | None
    position_end: float | None

    @property
    def clamp_layers(self) -> tuple[int, int]:
        return self.latch_layer, self.final_layer

    def position_gate(self, positions: Tensor) -> Tensor | None:
        if self.position_start is None:
            return None
        assert self.position_end is not None
        span = max(1.0, self.position_end - self.position_start)
        return ((positions.float() - self.position_start) / span).clamp(0.0, 1.0).unsqueeze(-1)


@lru_cache(maxsize=2)
def load_sidecar(model_path: str) -> tuple[HookSpec, dict[str, Any]]:
    """Read a staged intervention once and verify its companion digest."""
    directory = Path(model_path)
    manifest = json.loads((directory / H3_ORTH_EXPORT_MANIFEST).read_text())["companion_runtime_hook"]
    contents = (directory / H3_ORTH_SIDECAR).read_bytes()
    if manifest["filename"] != H3_ORTH_SIDECAR or sha256(contents).hexdigest() != manifest["sha256"]:
        raise ValueError("H3-orth runtime sidecar does not match the exported checkpoint")
    with np.load(io.BytesIO(contents), allow_pickle=False) as data:
        spec = json.loads(str(data["spec_json"].item()))
        layers = tuple(spec["f1_layers"])
        heads = tuple(spec["f2_layers"])
        position_start = spec.get("pos_gate_start")
        position_end = spec.get("pos_gate_end", position_start)
        if (
            len(layers) != 2
            or layers[0] < 0
            or layers[1] != layers[0] + 1
            or spec["f1_latch_layer"] != layers[0]
            or not heads
            or min(heads) < 0
            or len(set(heads)) != len(heads)
            or (position_start is not None and (position_end is None or not 0 <= position_start <= position_end))
            or any(spec.get(key) for key in ("static_layers", "f1_attn_layers", "f1_kvg0_layers"))
        ):
            raise ValueError("Invalid H3-orth intervention layers or position gate")
        for layer in layers:
            prefix = f"f1_L{layer}_"
            if not bool(data[prefix + "use_latched_gate"].item()):
                raise ValueError("H3-orth requires both clamps to use the shared latch")
            if bool(np.asarray(data.get(prefix + "unit_rms", 0)).item()) != (layer == layers[-1]):
                raise ValueError("H3-orth requires unit-RMS on the final clamp only")
        geometry = HookSpec(heads, *layers, spec["f1_latch_on_input"], position_start, position_end)
        return geometry, {key: data[key] for key in data.files if key != "spec_json"}


class _Float32Buffers(nn.Module):
    """Store hook coefficients outside model weights and preserve FP32 through model casts."""

    def __init__(self, arrays: dict[str, Any], prefix: str, names: tuple[str, ...], device: torch.device):
        super().__init__()
        for name in names:
            data = np.asarray(arrays[prefix + name], dtype=np.float32)
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite H3-orth coefficient {prefix}{name}")
            self.register_buffer(name, torch.as_tensor(data.copy(), device=device), persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Megatron's Float16Module casts the entire learner. Move coefficients to the
        # target device while preserving the precision used by the reference hook.
        first = next(self.buffers())
        device = fn(first.new_empty(0)).device
        for name, buffer in self.named_buffers():
            self._buffers[name] = buffer.to(device=device)
        return self


class LoopProbe(_Float32Buffers):
    """Frozen per-token sigmoid probe evaluated on the full residual stream."""

    def __init__(self, arrays: dict[str, Any], prefix: str, device: torch.device, *, head_scaling: bool = False):
        names = ("w", "b", "sharpness", "delta_scale") if head_scaling else ("w", "b", "sharpness")
        super().__init__(arrays, prefix, names, device)
        if head_scaling:
            self.delta_scale = self.delta_scale.flatten()

    def forward(self, residual: Tensor, position_gate: Tensor | None = None) -> Tensor:
        probability = torch.sigmoid(F.linear(residual.float(), self.w, self.b) * self.sharpness)
        return probability if position_gate is None else probability * position_gate

    def head_scale(self, residual: Tensor, position_gate: Tensor | None = None) -> Tensor:
        return 1.0 + self(residual, position_gate).unsqueeze(-1) * self.delta_scale[:, None]


class SparseClamp(_Float32Buffers):
    """Subtract the exit-orthogonal JumpReLU reconstruction from a layer's output."""

    def __init__(self, arrays: dict[str, Any], layer: int, device: torch.device):
        prefix = f"f1_L{layer}_"
        super().__init__(arrays, prefix, ("w_enc", "b_enc", "w_dec", "b_dec", "thresh", "alpha"), device)
        self.unit_rms = bool(np.asarray(arrays.get(prefix + "unit_rms", 0)).item())
        self.norm_cap = float(np.asarray(arrays.get(prefix + "norm_cap", 0)).item())

    def forward(self, residual: Tensor, gate: Tensor) -> Tensor:
        output = residual.float()
        rms = (output.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt() if self.unit_rms else None
        normalized = output / rms if rms is not None else output
        pre = F.linear(normalized - self.b_dec, self.w_enc, self.b_enc)
        sparse = torch.where(pre > self.thresh, pre, torch.zeros_like(pre))
        delta = F.linear((sparse * gate) * self.alpha, self.w_dec)
        if rms is not None:
            delta = delta * rms
        if self.norm_cap > 0:
            delta = torch.where(output.norm(dim=-1, keepdim=True) <= self.norm_cap, delta, torch.zeros_like(delta))
        return residual - delta.to(residual.dtype)


def scale_attention_heads(attention: Tensor, scale: Tensor) -> Tensor:
    """Apply one scale per full attention head after the native attention gate."""
    return (attention.reshape(*attention.shape[:-1], scale.size(-2), -1) * scale.to(attention.dtype)).reshape(
        attention.shape
    )
