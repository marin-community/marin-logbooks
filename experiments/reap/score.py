# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score every Mochi expert from the captured router choices and expert inputs.

The REAP score of an expert is the mean, over the tokens that chose it, of its combine weight times the
norm of its output. The norm is taken twice: on the expert's own output, and after ``latent_up_proj``,
which is what reaches the residual stream. Scores are kept per calibration category, per random half of
the prompts, and for trained and other positions, so stability checks need no second pass.

``--check`` also rebuilds the experts' combined output from the records and compares it with the output
vLLM computed.
"""

import argparse
import concurrent.futures
import io
import json
import logging
import multiprocessing
import struct
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from fsspec.core import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.post_training.mochi_assets import MOCHI_STEP_400407_EXPORT
from experiments.reap.mix import MIX
from experiments.reap.server import result

TYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "I16": torch.int16,
    "I32": torch.int32,
}
READERS = 24


class Tensors:
    """Named tensors read by byte range from safetensors files in the object store."""

    def __init__(self, urls: list[str]) -> None:
        self.entries: dict[str, list[tuple[str, dict, int]]] = {}
        with concurrent.futures.ThreadPoolExecutor(READERS) as pool:
            for url, (header, start) in zip(urls, pool.map(self._header, urls), strict=True):
                for name, entry in header.items():
                    if name != "__metadata__":
                        self.entries.setdefault(name, []).append((url, entry, start))

    @staticmethod
    def _read(url: str, start: int, end: int) -> bytes:
        filesystem, path = url_to_fs(url)
        return filesystem.cat_file(path, start=start, end=end)

    @classmethod
    def _header(cls, url: str) -> tuple[dict, int]:
        size = struct.unpack("<Q", cls._read(url, 0, 8))[0]
        return json.loads(cls._read(url, 8, 8 + size)), 8 + size

    def read(self, name: str) -> torch.Tensor:
        """The tensor called ``name``, joined over the files that hold it."""
        parts = []
        for url, entry, base in self.entries[name]:
            begin, end = entry["data_offsets"]
            data = bytearray(self._read(url, base + begin, base + end))
            parts.append(torch.frombuffer(data, dtype=TYPES[entry["dtype"]]).view(entry["shape"]))
        return torch.cat(parts)

    def read_all(self, names: list[str]) -> list[torch.Tensor]:
        with concurrent.futures.ThreadPoolExecutor(READERS) as pool:
            return list(pool.map(self.read, names))


def checkpoint_urls(model: str) -> list[str]:
    index = json.loads(StoragePath(prefix_join(model, "model.safetensors.index.json")).read_bytes())
    return [prefix_join(model, shard) for shard in sorted(set(index["weight_map"].values()))]


def expert_output(latent: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    return (F.silu(latent @ gate.T) * (latent @ up.T)) @ down.T


def score_layer(
    experts: int,
    chosen: torch.Tensor,
    weights: torch.Tensor,
    latent: torch.Tensor,
    group: torch.Tensor,
    groups: int,
    read_expert,
    up_projection: torch.Tensor,
    combined: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sums per expert and group, shaped ``(experts, groups, 3)``: tokens, score before and after the up projection.

    ``combined`` receives the weighted sum of the expert outputs when it is given.
    """
    sums = torch.zeros(experts, groups, 3, dtype=torch.float64, device=latent.device)
    for expert in range(experts):
        token, slot = torch.nonzero(chosen == expert, as_tuple=True)
        if not len(token):
            continue
        gate, up, down = read_expert(expert)
        output = expert_output(latent[token].float(), gate, up, down) * weights[token, slot, None]
        if combined is not None:
            combined.index_add_(0, token, output)
        values = torch.stack(
            [torch.ones(len(token), device=latent.device), output.norm(dim=-1), (output @ up_projection.T).norm(dim=-1)],
            dim=-1,
        )
        sums[expert].index_add_(0, group[token], values.double())
    return sums, combined


def score_layers(gpu: int, layers: list[int], args: argparse.Namespace, files: list[str]) -> None:
    configure_logging(level=logging.INFO)
    configure_coreweave_s3()
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    records, model = Tensors(files), Tensors(checkpoint_urls(args.model))
    experts = json.loads(StoragePath(prefix_join(args.model, "config.json")).read_bytes())["num_experts"]
    with StoragePath(args.calibration).open("rb") as stream:
        table = pq.read_table(stream, columns=["category", "trained", "sampled"])
    rows, samples = records.read("rows").tolist(), records.read("samples").tolist()
    names = list(MIX)
    category, half, trained = [], [], []
    for row, count in zip(rows, samples, strict=True):
        positions = np.array(table["sampled"][row].as_py()[:count])
        category.append(np.full(count, names.index(table["category"][row].as_py())))
        half.append(np.full(count, row % 2))
        trained.append(np.array(table["trained"][row].as_py())[positions].astype(int))
    group = np.concatenate(category) * 4 + np.concatenate(half) * 2 + np.concatenate(trained)
    group = torch.from_numpy(group).to(device)
    for layer in layers:
        started = time.monotonic()
        wanted = ["experts", "weights", "latent", *(["routed"] if args.check else [])]
        chosen, weights, latent, *routed = (
            value.to(device) for value in records.read_all([f"{name}.{layer}" for name in wanted])
        )
        prefix = f"model.layers.{layer}.mlp"
        up_projection = model.read(f"{prefix}.latent_up_proj.weight").to(device).float()
        with concurrent.futures.ThreadPoolExecutor(READERS) as pool:
            # Sixteen experts of read-ahead keep the GPU busy without holding a whole layer in host memory.
            ahead: dict[int, list[concurrent.futures.Future]] = {}

            def request(expert: int, layer_prefix: str = prefix, reader=pool, waiting=ahead) -> None:
                if expert < experts and expert not in waiting:
                    waiting[expert] = [
                        reader.submit(model.read, f"{layer_prefix}.experts.{expert}.{name}.weight")
                        for name in ("gate_proj", "up_proj", "down_proj")
                    ]

            def read_expert(expert: int, ask=request, waiting=ahead) -> list[torch.Tensor]:
                for upcoming in range(expert, expert + 16):
                    ask(upcoming)
                return [part.result().to(device).float() for part in waiting.pop(expert)]

            combined = torch.zeros_like(latent, dtype=torch.float32) if args.check else None
            sums, combined = score_layer(
                experts, chosen, weights, latent, group, 4 * len(names), read_expert, up_projection, combined
            )
        output = {
            "sums": sums.view(experts, len(names), 2, 2, 3).cpu().numpy(),
            "counts": sum_records(records, f"counts.{layer}", rows, table, names),
            "weight_sums": sum_records(records, f"weight_sums.{layer}", rows, table, names),
        }
        if args.check:
            error = (combined - routed[0].float()).norm(dim=-1) / routed[0].float().norm(dim=-1).clamp(min=1e-6)
            result(f"layer {layer} rebuilt output: median error {error.median():.4f}, p99 {error.quantile(0.99):.4f}")
        buffer = io.BytesIO()
        np.savez(buffer, **output)
        StoragePath(prefix_join(args.output, f"layer-{layer:02d}.npz")).write_bytes(buffer.getvalue())
        result(f"layer {layer} scored in {time.monotonic() - started:.0f} s")


def sum_records(records: Tensors, name: str, rows: list[int], table, names: list[str]) -> np.ndarray:
    """All-token totals shaped ``(experts, categories, halves, trained)`` from the per-prompt records."""
    values = records.read(name).numpy().astype(np.float64)
    out = np.zeros((values.shape[-1], len(names), 2, 2))
    for row, value in zip(rows, values, strict=True):
        out[:, names.index(table["category"][row].as_py()), row % 2] += value.T
    return out


def main() -> None:
    configure_logging(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True, help="Directory of capture-*.safetensors files.")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompts", type=int, required=True, help="How many prompts were captured.")
    parser.add_argument("--model", default=MOCHI_STEP_400407_EXPORT)
    parser.add_argument("--layers", type=int, nargs="*", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    files = sorted(str(path) for path in StoragePath(args.records).ls() if path.name.endswith(".safetensors"))
    rows = Tensors(files).read("rows").tolist()
    if sorted(rows) != list(range(args.prompts)):
        missing, repeated = len(set(range(args.prompts)) - set(rows)), len(rows) - len(set(rows))
        raise RuntimeError(f"{len(rows)} records for {args.prompts} prompts: {missing} missing, {repeated} repeated")
    result(f"all {args.prompts} prompts recorded once in {len(files)} files")
    layers = args.layers or list(range(48))
    gpus = max(1, torch.cuda.device_count())
    result(f"scoring {len(layers)} layers on {torch.cuda.device_count()} GPUs, torch {torch.__version__}")
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=score_layers, args=(gpu, layers[gpu::gpus], args, files)) for gpu in range(gpus)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if any(worker.exitcode for worker in workers):
        raise RuntimeError(f"scoring workers exited with {[worker.exitcode for worker in workers]}")
    result("SCORES DONE")


if __name__ == "__main__":
    main()
