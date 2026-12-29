# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test the capture plugin inside vLLM on a small random GrugMoE, on two GPUs.

One server runs with the plugin and one without. The records must cover every prompt once, rebuild the
experts' combined output, and leave the prompt log-probabilities unchanged.
"""

import os

import numpy as np
import torch
from safetensors.torch import load_file

from experiments.reap.capture import FLUSH_PROMPT, PLUGIN, STEP_TOKENS, write_table
from experiments.reap.h100_smoke import small_checkpoints
from experiments.reap.mix import SAMPLES_PER_PROMPT
from experiments.reap.score import Tensors, score_layer
from experiments.reap.server import ROOT, Server, log_host_memory, result
from experiments.reap.vllm_plugin.reap_capture import CHECK_ENV, OUTPUT_ENV, TABLE_ENV

LAYERS, EXPERTS = 4, 32
LENGTHS = [130, 131, 200, 256, 513, 1024, 2047, 2048, 2049, 5000, 12000, 16384] * 2


def make_prompts() -> list[dict]:
    rng = np.random.default_rng(0)
    return [
        {
            "input_ids": rng.integers(2000, 120000, length).tolist(),
            "trained": (rng.random(length) < 0.5).tolist(),
            "sampled": np.sort(rng.choice(np.arange(1, length), SAMPLES_PER_PROMPT, replace=False)).tolist(),
        }
        for length in LENGTHS
    ]


def main() -> None:
    log_host_memory(3)
    records = ROOT / "records"
    records.mkdir(parents=True, exist_ok=True)
    prompts = make_prompts()
    write_table(prompts, ROOT / "table.npz")
    model = small_checkpoints(LAYERS, EXPERTS)["bf16"]
    args = [
        "--max-model-len", str(STEP_TOKENS), "--gpu-memory-utilization", "0.6", "--max-num-seqs", "8",
        "--no-enable-prefix-caching",
        # On one GB200 GPU vLLM would pick FlashInfer CUTLASS, which compiles for more than 20 minutes.
        "--moe-backend", "triton",
    ]  # fmt: skip
    plugin = {
        "PYTHONPATH": os.pathsep.join(filter(None, (str(PLUGIN), os.environ.get("PYTHONPATH")))),
        TABLE_ENV: str(ROOT / "table.npz"),
        OUTPUT_ENV: str(records),
        CHECK_ENV: "1",
    }
    taps = ["vllm::reap_tap_input", "vllm::reap_tap_output"]
    servers = [
        Server("plain", model, 8100, "0", args, max_num_batched_tokens=STEP_TOKENS),
        Server(
            "tapped", model, 8200, "1", args, environment=plugin, splitting_ops=taps, max_num_batched_tokens=STEP_TOKENS
        ),
    ]
    scores = []
    for server in servers:
        ready = server.wait(1200)
        server.report(tail=0 if ready else 60)
        if not ready:
            raise RuntimeError(f"{server.name} did not start")
        values = []
        for prompt in prompts:
            tokens = prompt["input_ids"]
            # Prompt log-probabilities of a long prompt need more memory than this check is worth.
            wants = {"prompt_logprobs": 0} if len(tokens) <= 2049 else {}
            choice = server.complete(tokens, max_tokens=1, **wants)["choices"][0]
            if wants:
                entries = zip(tokens[1:], choice["prompt_logprobs"][1:], strict=True)
                values += [entry[str(token)]["logprob"] for token, entry in entries]
        server.complete(FLUSH_PROMPT.tolist(), max_tokens=1)
        scores.append(torch.tensor(values))
        server.stop()
    gap = (scores[0] - scores[1]).abs()
    result(f"tapped vs plain: mean |dlogp| {gap.mean():.6f}, max {gap.max():.5f}, n {len(gap)}")

    files = [str(path) for path in records.glob("*.safetensors")]
    tensors = Tensors(files)
    rows = tensors.read("rows").tolist()
    result(f"{len(rows)} records, every prompt once: {sorted(rows) == list(range(len(prompts)))}")
    counted = tensors.read("counts.0").sum((1, 2)).tolist()
    result(f"token counts right: {counted == [8 * LENGTHS[row] for row in rows]}")
    weights = {
        name: value.cuda().float() for name, value in load_file(model / "model.safetensors").items() if "mlp" in name
    }
    for layer in range(LAYERS):
        names = [f"{name}.{layer}" for name in ("experts", "weights", "latent", "routed")]
        chosen, gates, latent, routed = (value.cuda() for value in tensors.read_all(names))
        prefix = f"model.layers.{layer}.mlp"

        def read_expert(expert: int, base: str = prefix) -> list[torch.Tensor]:
            return [weights[f"{base}.experts.{expert}.{name}.weight"] for name in ("gate_proj", "up_proj", "down_proj")]

        group = torch.zeros(len(chosen), dtype=torch.long, device="cuda")
        up_projection = weights[f"{prefix}.latent_up_proj.weight"]
        combined = torch.zeros_like(latent, dtype=torch.float32)
        _, combined = score_layer(EXPERTS, chosen, gates, latent, group, 1, read_expert, up_projection, combined)
        error = (combined - routed.float()).norm(dim=-1) / routed.float().norm(dim=-1).clamp(min=1e-6)
        result(f"layer {layer} rebuilt output: median error {error.median():.4f}, max {error.max():.4f}")
    result("CAPTURE SMOKE DONE")


if __name__ == "__main__":
    main()
