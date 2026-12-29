# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""vLLM plugin that records what GrugMoE's router chose and what its experts read during prefill.

Every MoE layer passes its expert input through ``vllm::reap_tap_input``. The op is one of vLLM's
splitting ops, so its body runs between the compiled pieces of a prefill and CUDA graphs stay on. A
prompt is recorded only when its exact tokens are in the calibration table, so warmup and the dummy
batches of idle data-parallel ranks are ignored. Decode steps are not recorded.

For every recorded prompt the plugin keeps, per layer and expert, how many tokens chose the expert and
the sum of their combine weights, split by whether the token predicts a trained token. For the table's
sampled positions it also keeps the expert ids, combine weights and expert input vectors.

The table's last prompt is a flush marker: it writes the rank's remaining records before it returns.
"""

import dataclasses
import hashlib
import os
import uuid

import numpy as np
import torch
from safetensors.torch import save_file

TABLE_ENV = "REAP_CAPTURE_TABLE"
OUTPUT_ENV = "REAP_CAPTURE_OUTPUT"
CHECK_ENV = "REAP_CAPTURE_CHECK"
"""When set, also record the experts' combined output at the sampled positions."""
PROMPTS_PER_FILE = 64
COMBINE_SUM = 2.5
COMBINE_EPS = 1e-9


def prompt_key(tokens: np.ndarray) -> bytes:
    return hashlib.sha256(np.ascontiguousarray(tokens, dtype=np.int32).tobytes()).digest()


def prompt_segments(positions: np.ndarray) -> list[tuple[int, int]]:
    """``(start, length)`` of every run in a flat batch that begins at position 0 and counts up by one."""
    breaks = np.flatnonzero(np.diff(positions) != 1) + 1
    starts = np.concatenate([[0], breaks]).astype(int)
    ends = np.append(starts[1:], len(positions))
    return [(int(s), int(e - s)) for s, e in zip(starts, ends, strict=True) if positions[s] == 0]


def route(logits: torch.Tensor, bias: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """GrugMoeRouter's choice: biased top-(K+1) without the last, and normalized sigmoid weights."""
    logits = logits.float()
    selected = torch.topk(logits + bias.float(), k=top_k + 1, dim=-1).indices[:, :top_k]
    weights = torch.sigmoid(torch.gather(logits, -1, selected))
    return selected, weights * (COMBINE_SUM / (weights.sum(-1, keepdim=True) + COMBINE_EPS))


def tally(
    selected: torch.Tensor, weights: torch.Tensor, trained: torch.Tensor, experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token counts and combine-weight sums, each shaped ``(2, experts)``; row 1 holds the trained tokens."""
    slot = (selected + trained.long()[:, None] * experts).flatten()
    counts = torch.bincount(slot, minlength=2 * experts)
    sums = torch.zeros(2 * experts, dtype=torch.float64, device=slot.device)
    sums.scatter_add_(0, slot, weights.flatten().double())
    return counts.view(2, experts), sums.view(2, experts)


@dataclasses.dataclass
class Prompt:
    row: int
    start: int
    length: int
    trained: torch.Tensor
    sampled: torch.Tensor
    layers: dict[str, dict[int, torch.Tensor]] = dataclasses.field(default_factory=dict)

    def put(self, name: str, layer: int, value: torch.Tensor) -> None:
        self.layers.setdefault(name, {})[layer] = value


class Recorder:
    def __init__(self, table_path: str, output: str, check: bool) -> None:
        with np.load(table_path) as table:
            tokens, offsets = table["tokens"], table["offsets"]
            self.trained, self.sampled = table["trained"], table["sampled"]
            self.offsets = offsets
            self.flush_row = len(offsets) - 2
            self.rows = {prompt_key(tokens[offsets[i] : offsets[i + 1]]): i for i in range(len(offsets) - 1)}
        if len(self.rows) != len(offsets) - 1:
            raise ValueError("the calibration table repeats a prompt")
        self.output, self.check = output, check
        self.active: list[Prompt] = []
        self.pending: list[Prompt] = []
        self.num_layers = 0
        self.flushing = False

    def begin(self, input_ids: torch.Tensor | None, positions: torch.Tensor) -> None:
        self.active, self.flushing = [], False
        # A full decode graph is recorded around this call, and CUDA forbids host copies while it is.
        if input_ids is None or (input_ids.is_cuda and torch.cuda.is_current_stream_capturing()):
            return
        ids, places = input_ids.cpu().numpy(), positions.cpu().numpy()
        for start, length in prompt_segments(places):
            row = self.rows.get(prompt_key(ids[start : start + length]))
            if row is None:
                continue
            if row == self.flush_row:
                self.flushing = True
                continue
            sampled = self.sampled[row]
            begin = self.offsets[row]
            self.active.append(
                Prompt(
                    row,
                    start,
                    length,
                    torch.from_numpy(self.trained[begin : begin + length]).to(input_ids.device),
                    torch.from_numpy(sampled[sampled >= 0].astype(np.int64)).to(input_ids.device),
                )
            )

    def tap_input(self, latent: torch.Tensor, logits: torch.Tensor, bias: torch.Tensor, layer: int, top_k: int) -> None:
        for prompt in self.active:
            span = slice(prompt.start, prompt.start + prompt.length)
            selected, weights = route(logits[span], bias, top_k)
            counts, sums = tally(selected, weights, prompt.trained, logits.shape[-1])
            prompt.put("counts", layer, counts.to(torch.int32))
            prompt.put("weight_sums", layer, sums.float())
            prompt.put("experts", layer, selected[prompt.sampled].to(torch.int16))
            prompt.put("weights", layer, weights[prompt.sampled])
            prompt.put("latent", layer, latent[span][prompt.sampled].clone())

    def tap_output(self, routed: torch.Tensor, layer: int) -> None:
        for prompt in self.active:
            span = slice(prompt.start, prompt.start + prompt.length)
            prompt.put("routed", layer, routed[span][prompt.sampled].clone())

    def finish_layer(self, layer: int) -> None:
        """Move the batch to host memory after the last layer, and write once enough prompts are held."""
        if layer != self.num_layers - 1:
            return
        for prompt in self.active:
            if any(sorted(by_layer) != list(range(self.num_layers)) for by_layer in prompt.layers.values()):
                raise RuntimeError(f"prompt {prompt.row} was not recorded at every layer")
            prompt.layers = {
                name: {index: value.cpu() for index, value in by_layer.items()}
                for name, by_layer in prompt.layers.items()
            }
            self.pending.append(prompt)
        self.active = []
        if len(self.pending) >= PROMPTS_PER_FILE or (self.flushing and self.pending):
            self.write()
        self.flushing = False

    def write(self) -> None:
        tensors = {
            "rows": torch.tensor([prompt.row for prompt in self.pending], dtype=torch.int32),
            "samples": torch.tensor([len(prompt.sampled) for prompt in self.pending], dtype=torch.int32),
        }
        for name in self.pending[0].layers:
            join = torch.stack if name in ("counts", "weight_sums") else torch.cat
            for layer in range(self.num_layers):
                tensors[f"{name}.{layer}"] = join([prompt.layers[name][layer] for prompt in self.pending]).contiguous()
        path = os.path.join(self.output, f"capture-{uuid.uuid4().hex}.safetensors")
        save_file(tensors, path + ".tmp")
        os.replace(path + ".tmp", path)
        self.pending = []


_RECORDER: Recorder | None = None


def _tap_input(
    latent: torch.Tensor, logits: torch.Tensor, bias: torch.Tensor, output: torch.Tensor, layer: int, top_k: int
) -> None:
    output.copy_(latent)
    if _RECORDER is not None and (_RECORDER.active or _RECORDER.flushing):
        _RECORDER.tap_input(latent, logits, bias, layer, top_k)
        if not _RECORDER.check:
            _RECORDER.finish_layer(layer)


def _tap_output(routed: torch.Tensor, output: torch.Tensor, layer: int) -> None:
    output.copy_(routed)
    if _RECORDER is not None and (_RECORDER.active or _RECORDER.flushing):
        _RECORDER.tap_output(routed, layer)
        _RECORDER.finish_layer(layer)


def register() -> None:
    """Route GrugMoeMLP through the taps. vLLM calls this once in every process it starts."""
    if TABLE_ENV not in os.environ:
        return
    # vLLM is importable only inside the server's own environment.
    from vllm.model_executor.models import grugmoe  # noqa: PLC0415
    from vllm.utils.torch_utils import direct_register_custom_op  # noqa: PLC0415

    check = bool(os.environ.get(CHECK_ENV))
    direct_register_custom_op(
        op_name="reap_tap_input",
        op_func=_tap_input,
        mutates_args=["output"],
        fake_impl=lambda latent, logits, bias, output, layer, top_k: None,
    )
    direct_register_custom_op(
        op_name="reap_tap_output",
        op_func=_tap_output,
        mutates_args=["output"],
        fake_impl=lambda routed, output, layer: None,
    )
    build_mlp, run_model = grugmoe.GrugMoeMLP.__init__, grugmoe.GrugMoeForCausalLM.forward

    def init(self, *args, prefix: str = "", **kwargs) -> None:
        build_mlp(self, *args, prefix=prefix, **kwargs)
        self.reap_layer = grugmoe.extract_layer_index(prefix)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.reshape(-1, x.shape[-1])
        self.experts.router.bias = self.router.bias
        routed_input = self._routed_input(x_flat)
        router_logits = self._router_logits(x_flat)
        tapped = torch.empty_like(routed_input)
        torch.ops.vllm.reap_tap_input(
            routed_input, router_logits, self.router.bias, tapped, self.reap_layer, self.cfg.num_experts_per_token
        )
        out = self.experts(hidden_states=tapped, router_logits=router_logits)
        if check:
            copied = torch.empty_like(out)
            torch.ops.vllm.reap_tap_output(out, copied, self.reap_layer)
            out = copied
        return self._expand_routed_output(out).to(x.dtype).reshape(x.shape)

    def model_forward(self, input_ids, positions, *args, **kwargs):
        global _RECORDER
        if _RECORDER is None:
            _RECORDER = Recorder(os.environ[TABLE_ENV], os.environ[OUTPUT_ENV], check)
            _RECORDER.num_layers = self.config.num_layers
        _RECORDER.begin(input_ids, positions)
        return run_model(self, input_ids, positions, *args, **kwargs)

    grugmoe.GrugMoeMLP.__init__ = init
    grugmoe.GrugMoeMLP.forward = forward
    grugmoe.GrugMoeForCausalLM.forward = model_forward
