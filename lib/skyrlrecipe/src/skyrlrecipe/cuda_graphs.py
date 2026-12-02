# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate measured serving graph capture without importing a GPU runtime."""

from collections.abc import Mapping, Sequence
from typing import Any

GRUG_SPLITTING_OPS = (
    "vllm::unified_attention_with_output",
    "vllm::unified_kv_cache_update",
    "vllm::grug_moe_short_conv",
)


def validate_cuda_graph_capture(workers: Sequence[Mapping[str, Any]], *, expected_workers: int) -> None:
    """Require compiled, captured CUDA graphs on every distinct expected GPU."""
    if expected_workers < 1 or len(workers) != expected_workers:
        raise ValueError(f"CUDA graph capture requires {expected_workers} worker reports, found {len(workers)}")
    devices = [worker["gpu_uuid"] for worker in workers]
    if any(not device for device in devices) or len(set(devices)) != expected_workers:
        raise ValueError("CUDA graph capture reports contain missing or duplicate GPU identities")
    for worker in workers:
        if worker["compilation_mode"] != 3 or worker["cudagraph_mode"] not in (
            "PIECEWISE",
            "FULL",
            "FULL_DECODE_ONLY",
            "FULL_AND_PIECEWISE",
        ):
            raise ValueError(f"Compilation/CUDA graphs disabled on GPU {worker['gpu_uuid']}")
        if worker["capture_triggers"] < 1 or worker["graphs_captured"] < 1 or not worker["capture_sizes"]:
            raise ValueError(f"No demonstrated CUDA graph capture on GPU {worker['gpu_uuid']}")
