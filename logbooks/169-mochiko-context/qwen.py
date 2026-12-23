# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced, text-only Qwen3.5 Base references for Mochiko."""

from collections.abc import Iterator

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

_MOE_SIZE = "35B-A3B"
_REVISIONS = {
    "0.8B": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "2B": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
    "9B": "68c46c4b3498877f3ef123c856ecfde50c39f404",
    _MOE_SIZE: "0f0813072d2358973511097385626f21fcb6d422",
}
_PROJECTION_CHUNK = 512
# At 262K the 35B model has 2**31 QKV elements before padding, and the
# routed hidden states expand to 2**32. Keep each kernel below signed int32
# indexing while retaining the original operations through 65,536 tokens.
_MAX_ELEMENTS = 1 << 30


class _TiledConv1d(torch.nn.Module):
    """Evaluate the original causal convolution in time tiles, including its padded suffix."""

    def __init__(self, conv: torch.nn.Conv1d, max_elements: int):
        super().__init__()
        if (
            conv.groups != conv.in_channels
            or conv.out_channels != conv.in_channels
            or conv.padding != (conv.kernel_size[0] - 1,)
            or conv.padding_mode != "zeros"
            or conv.stride != (1,)
            or conv.dilation != (1,)
        ):
            raise ValueError("Expected Qwen's unit-stride causal depthwise convolution")
        self.conv = conv
        self.max_elements = max_elements

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, length = x.shape
        pad = self.conv.padding[0]
        span = 1 + sum((n - 1) * stride for n, stride in zip(x.shape, x.stride(), strict=True))
        if max(span, batch * channels * (length + 2 * pad)) <= self.max_elements:
            return self.conv(x)

        # One left halo of real tokens, plus both implicit zero pads. Clone
        # after slicing so a transposed QKV view cannot retain oversized strides.
        step = self.max_elements // channels - 3 * pad
        if step <= 0:
            raise ValueError("Convolution tile cannot fit one token and its halo")
        output = x.new_empty((batch, channels, length + pad))
        for row in range(batch):
            for start in range(0, length, step):
                stop = min(length, start + step)
                left = max(0, start - pad)
                tile = x[row : row + 1, :, left:stop].clone(memory_format=torch.contiguous_format)
                values = self.conv(tile)
                # Only the last tile owns the trailing zero-padded outputs.
                end = stop + pad if stop == length else stop
                output[row : row + 1, :, start:end] = values[:, :, start - left : end - left]
                del tile, values  # Release both multi-GB buffers before the next allocation.
        return output


class _TiledExperts(torch.nn.Module):
    """Bound grouped-MM temporaries after the router has selected experts per token."""

    def __init__(self, experts: torch.nn.Module, max_elements: int):
        super().__init__()
        self.experts = experts
        self.max_elements = max_elements

    def forward(self, hidden: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        width = max(hidden.shape[-1], 2 * self.experts.intermediate_dim)
        step = self.max_elements // (indices.shape[-1] * width)
        if step == 0:
            raise ValueError("Expert tile cannot fit one routed token")
        if len(hidden) <= step:
            return self.experts(hidden, indices, weights)
        output = torch.empty_like(hidden)
        for start in range(0, len(hidden), step):
            rows = slice(start, start + step)
            output[rows] = self.experts(hidden[rows], indices[rows], weights[rows])
        return output


def _moe_device_map(num_layers: int, num_devices: int) -> dict[str, int]:
    """Keep contiguous whole layers on each GPU and project selected rows on the input GPU."""
    if num_devices not in (2, 4):
        raise ValueError("Qwen3.5-35B-A3B requires a single process with 2 or 4 visible GPUs")
    return {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        **{f"model.layers.{i}": i * num_devices // num_layers for i in range(num_layers)},
        "model.norm": 0,
        "lm_head": 0,
    }


def _load_moe(repo: str, revision: str, device: str) -> Qwen3_5MoeForCausalLM:
    config = Qwen3_5MoeTextConfig.from_pretrained(repo, revision=revision)
    placement = "cpu" if device == "cpu" else _moe_device_map(config.num_hidden_layers, torch.cuda.device_count())
    model, info = Qwen3_5MoeForCausalLM.from_pretrained(
        repo,
        revision=revision,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        experts_implementation="grouped_mm",
        device_map=placement,
        output_loading_info=True,
    )
    if info["missing_keys"]:
        raise ValueError(f"Missing Qwen text weights in {repo}: {info['missing_keys']}")
    # Wrap after dispatch and call the original modules so Accelerate still
    # runs their device hooks. Attention itself always sees the entire history.
    for layer in model.model.layers:
        if layer.layer_type == "linear_attention" and layer.linear_attn.causal_conv1d_fn is None:
            layer.linear_attn.conv1d = _TiledConv1d(layer.linear_attn.conv1d, _MAX_ELEMENTS)
        layer.mlp.experts = _TiledExperts(layer.mlp.experts, _MAX_ELEMENTS)
    return model.eval()


class QwenScorer:
    """Score the same raw targets as Mochiko with Qwen's own tokenizer."""

    def __init__(self, size: str, *, device: str = "cuda"):
        revision = _REVISIONS[size]
        repo = f"Qwen/Qwen3.5-{size}-Base"
        self.checkpoint = f"{repo}@{revision}"
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        # Preserve the exact UTF-8 strings, including decomposed accents in PG19.
        self.tokenizer.backend_tokenizer.normalizer = None
        if size == _MOE_SIZE:
            self.model = _load_moe(repo, revision, device)
            return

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
    def causal_logits(self, tokens: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Project a small set of positions with the entire suffix present for causality checks."""
        # _score_chunks trims after the last requested predictor. Include the
        # final input position so that future tokens reach the model.
        indices = np.pad(positions, ((0, 0), (0, 1)), constant_values=tokens.shape[1] - 1)
        chunks = self._score_chunks(tokens, indices, np.zeros_like(indices))
        logits = torch.cat([values for _, values in chunks]).reshape(*indices.shape, -1)
        return logits[:, :-1].cpu().numpy()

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
