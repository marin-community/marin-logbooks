# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check 8-bit GrugMoE experts on one 8x H100 node, with random weights in Mochi's shapes.

Part A compares prompt log-probabilities on a 4-layer, 32-expert model: BF16, BF16 rebuilt from the
MXFP8 values, MXFP8, and online FP8. Part B starts the 48-layer, 192-expert MXFP8 shape and reports
memory, KV space, graph capture and decode speed. Random weights say nothing about model quality.
"""

import concurrent.futures
import functools
import json
import random
import subprocess
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from experiments.reap.server import ROOT, Server, result

CONFIG = json.loads(Path(__file__).with_name("mochi_mxfp8_config.json").read_text())
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def write_config(path: Path, *, layers: int, experts: int, quantized: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    config = {**CONFIG, "num_hidden_layers": layers, "num_experts": experts}
    if not quantized:
        config.pop("quantization_config")
    (path / "config.json").write_text(json.dumps(config))


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MXFP8 values, E8M0 scale codes, and the BF16 weight those two stand for."""
    blocks = weight.float().view(weight.shape[0], -1, 32)
    code = (torch.ceil(torch.log2(blocks.abs().amax(-1).clamp(min=1e-30) / 448.0)) + 127).clamp(0, 254)
    scale = torch.exp2(code - 127).unsqueeze(-1)
    values = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    rebuilt = (values.float() * scale).view_as(weight).to(torch.bfloat16)
    return values.view_as(weight).contiguous(), code.to(torch.uint8), rebuilt


def small_checkpoints(layers: int, experts: int) -> dict[str, Path]:
    torch.manual_seed(0)
    h, d, v = 6144, 3072, CONFIG["vocab_size"]

    def normal(*shape: int, scale: float = 1.0) -> torch.Tensor:
        noise = torch.randn(*shape, device=DEVICE) * scale / shape[-1] ** 0.5
        return noise.to(torch.bfloat16).cpu()

    ones = lambda n: torch.ones(n, dtype=torch.bfloat16)  # noqa: E731
    dense = {
        "model.embed_tokens.weight": normal(v, h, scale=h**0.5),
        "lm_head.weight": normal(v, h, scale=3.0),
        "model.embed_norm.weight": ones(h),
        "model.norm.weight": ones(h),
    }
    for name in ("model.embed_gated_norm", "model.final_gated_norm"):
        dense[f"{name}.down_proj.weight"], dense[f"{name}.up_proj.weight"] = normal(128, h), normal(h, 128)
    original, rebuilt, packed = {}, {}, {}
    for layer in range(layers):
        p = f"model.layers.{layer}"
        for name in ("attn_gated_norm", "mlp_gated_norm"):
            dense[f"{p}.{name}.down_proj.weight"], dense[f"{p}.{name}.up_proj.weight"] = normal(128, h), normal(h, 128)
        for name in ("input_layernorm", "post_attention_layernorm"):
            dense[f"{p}.{name}.weight"] = ones(h)
        for name, shape in {
            "sconv_attn": (4, h),
            "sconv_mlp": (4, h),
            "self_attn.sconv_k": (4, 1536),
            "self_attn.attn_gate": (48, h),
            "self_attn.q_proj": (h, h),
            "self_attn.o_proj": (h, h),
            "self_attn.k_proj": (1536, h),
            "self_attn.v_proj": (1536, h),
            "mlp.router": (experts, h),
            "mlp.latent_down_proj": (d, h),
            "mlp.latent_up_proj": (h, d),
        }.items():
            dense[f"{p}.{name}.weight"] = normal(*shape)
        dense[f"{p}.mlp.router.bias"] = torch.zeros(experts, dtype=torch.bfloat16)
        dense[f"{p}.mlp.latent_norm.weight"] = ones(d)
        for shared in range(2):
            for name, shape in {"gate_proj": (d, h), "up_proj": (d, h), "down_proj": (h, d)}.items():
                dense[f"{p}.shared_experts.{shared}.{name}.weight"] = normal(*shape)
        for expert in range(experts):
            for name in ("gate_proj", "up_proj", "down_proj"):
                key = f"{p}.mlp.experts.{expert}.{name}.weight"
                original[key] = normal(d, d, scale=1.5)
                values, code, rebuilt[key] = quantize(original[key].to(DEVICE))
                packed[key], packed[f"{key}_scale"], rebuilt[key] = values.cpu(), code.cpu(), rebuilt[key].cpu()
    paths = {}
    for name, routed in {"bf16": original, "bf16-from-mxfp8": rebuilt, "mxfp8": packed}.items():
        paths[name] = ROOT / name
        write_config(paths[name], layers=layers, experts=experts, quantized=name == "mxfp8")
        save_file({**dense, **routed}, paths[name] / "model.safetensors")
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return paths


def kernel_check() -> None:
    paths = small_checkpoints(layers=4, experts=32)
    single = ["--max-model-len", "4096", "--gpu-memory-utilization", "0.7", "--no-enable-prefix-caching"]
    arms = {
        "bf16": (paths["bf16"], []),
        "bf16-repeat": (paths["bf16"], []),
        "bf16-from-mxfp8": (paths["bf16-from-mxfp8"], []),
        "mxfp8": (paths["mxfp8"], []),
        "fp8-online-all": (paths["bf16"], ["--quantization", "fp8"]),
    }
    servers = {
        name: Server(name, path, 8100 + 10 * i, str(i), single + extra)
        for i, (name, (path, extra)) in enumerate(arms.items())
    }
    rng = random.Random(0)
    prompts = [[rng.randrange(1000, 120000) for _ in range(n)] for n in (17, 64, 200, 513, 1024, 1800)]
    scores: dict[str, list[float]] = {}
    for name, server in servers.items():
        ready = server.wait(1500)
        server.report(tail=0 if ready else 40)
        if not ready:
            continue
        scores[name] = []
        for prompt in prompts:
            choice = server.complete(prompt, max_tokens=1, prompt_logprobs=0)["choices"][0]
            for token, entry in zip(prompt[1:], choice["prompt_logprobs"][1:], strict=True):
                scores[name].append(entry[str(token)]["logprob"])
    for server in servers.values():
        server.stop()

    def gap(a: str, b: str) -> None:
        if a in scores and b in scores:
            delta = (torch.tensor(scores[a]) - torch.tensor(scores[b])).abs()
            result(f"{a} vs {b}: mean |dlogp| {delta.mean():.5f}, max {delta.max():.4f}, n {len(delta)}")

    for name, values in scores.items():
        result(name, f"logp mean {torch.tensor(values).mean():.4f} std {torch.tensor(values).std():.4f}")
    gap("bf16", "bf16-repeat")
    gap("mxfp8", "bf16-from-mxfp8")
    gap("mxfp8", "bf16")
    gap("bf16-from-mxfp8", "bf16")
    gap("fp8-online-all", "bf16")


def measure_decode(server: Server) -> None:
    rng = random.Random(1)
    for concurrency in (8, 64):
        prompts = [[rng.randrange(1000, 120000) for _ in range(1024)] for _ in range(concurrency)]
        start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
            replies = list(pool.map(functools.partial(server.complete, max_tokens=256), prompts))
        seconds = time.monotonic() - start
        tokens = sum(reply["usage"]["completion_tokens"] for reply in replies)
        result(f"{server.name} c={concurrency}: {tokens / seconds:.0f} output tok/s, {seconds:.1f} s")


def fit_check() -> None:
    model = ROOT / "reap50"
    write_config(model, layers=48, experts=192, quantized=True)
    for length in (131072, 32768, 8192):
        server = Server(
            f"reap50-len{length}", model, 8300, "0,1,2,3,4,5,6,7",
            ["--load-format", "dummy", "--data-parallel-size", "8", "--enable-expert-parallel",
             "--gpu-memory-utilization", "0.9", "--max-num-seqs", "64", "--max-model-len", str(length)],
        )  # fmt: skip
        ready = server.wait(1500)
        server.report(tail=0 if ready else 25)
        query = ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"]
        subprocess.run(query, check=False)
        if ready:
            measure_decode(server)
        server.stop()
        if ready:
            return
        time.sleep(20)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    kernel_check()
    fit_check()
    result("SMOKE DONE")
