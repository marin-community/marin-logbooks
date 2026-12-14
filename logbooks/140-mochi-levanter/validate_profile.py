# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline behavior checks. No Iris submission, storage reads, real requests or GPU use."""

import json
import random
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .profile_math import analyze, is_decode, partition
from .profile_submit import summary
from .profile_worker import args_for_arm

rng = random.Random(1234)
for _ in range(200):
    spans = []
    slots = [[] for _ in range(32)]
    for _ in range(rng.randint(0, 25)):
        start = rng.randint(-12, 32)
        stop = start + rng.randint(1, 12)
        group = rng.choice("abt")
        spans.append((start, stop, group))
        for i in range(max(0, start), min(32, stop)):
            slots[i].append(group)
    expected = Counter("mixed_overlap" if len(set(groups)) > 1 else groups[0] if groups else "idle" for groups in slots)
    totals, overlap = partition(spans, 0, 32)
    assert totals == expected and overlap == sum(len(groups) > 1 for groups in slots)
print("200 reference timeline tests passed, including clipped, idle, simultaneous and cross-family intervals")


def schedule(counts, new=()):
    return SimpleNamespace(num_scheduled_tokens=dict(enumerate(counts)), scheduled_new_reqs=new)


assert is_decode(schedule([1, 1]))
assert not any(is_decode(r) for r in (schedule([]), schedule([1, 33]), schedule([1], [1])))
events = []


def event(cat, name, start, duration, correlation=None):
    events.append(
        dict(cat=cat, name=name, ts=start, dur=duration, tid=1, ph="X", args={"device": 0, "correlation": correlation})
    )


for j in range(10):
    t = j * 100
    event("user_annotation", "mochi.forward", t, 20)
    event("cuda_runtime", "cudaGraphLaunch", t + 3, 5)
    event("kernel", "flashinfer::BatchDecode", t + 8, 30)
    event("kernel", "ncclDevKernel_AllGather", t + 20, 24)
    event("kernel", "fused_moe_kernel", t + 44, 15)
    event("kernel", "vllm::custom_all_reduce", t + 59, 10)
    event("user_annotation", "mochi.sampler", t + 66, 8)
    event("cuda_runtime", "cudaLaunchKernel", t + 67, 4, j + 1)
    event("kernel", "vector_kernel", t + 77, 5, j + 1)
    event("kernel", "router_top_k", t + 82, 5)
    event("gpu_memcpy", "DtoH", t + 86, 6)
record = analyze({"traceEvents": events}, 2)
assert record["gpu_us"] == {
    "attention": 72,
    "mixed_overlap": 114,
    "collective_gather_scatter_or_a2a": 36,
    "expert_compute": 90,
    "tp_reduce_candidate": 60,
    "sampler": 30,
    "routing": 24,
    "copy_or_set": 30,
    "idle": 144,
}, record
assert record["sampler_correlations"] == record["forwards_with_graph_launch"] == 6
print("Disjoint attribution, sampler correlations and CUDA graph replay markers passed")
for tp in [1, 2]:
    args = args_for_arm("tp" + str(tp), SimpleNamespace(extra_cli_args=("--tensor-parallel-size", str(tp))), "model")
    assert args[2] == str(tp) and "--enforce-eager" not in args and "--no-enable-prefix-caching" in args
    assert json.loads(args[args.index("--compilation-config") + 1])["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert "--no-enable-log-requests" in args
    workers = [
        dict(
            record,
            ep=i,
            dp=i // tp,
            tp=i % tp,
            tp_size=tp,
            graph_modes={"FULL": 6},
            batch=[8 * tp] * 10,
            unprofiled_interval_us={"median": 82},
        )
        for i in range(16)
    ]
    sched = [
        dict(dp=i, schedule_us={"median": 2}, update_us={"median": 3}, interval_us={"median": 82})
        for i in range(16 // tp)
    ]
    r = summary([dict(gpu=workers, cpu=sched)], tp)
    assert np.isclose(sum(r["pooled_gpu_shares"].values()), 1.0)
    assert r["graph_replay_observed"] == 96
    workers[-1]["ep"] = 0
    try:
        summary([dict(gpu=workers, cpu=sched)], tp)
    except AssertionError:
        pass
    else:
        raise RuntimeError("Duplicate expert rank accepted")
print("Both layouts, rank coverage checks and graph settings passed")
with tempfile.TemporaryDirectory() as tmp:
    output = Path(tmp) / "cpu.json"
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        record_shapes=False,
        with_stack=False,
        with_modules=False,
        profile_memory=False,
        with_flops=False,
    ) as prof:
        for _ in range(10):
            with torch.profiler.record_function("mochi.forward"):
                torch.ones(2).sum()
    prof.export_chrome_trace(str(output))
    rows = json.loads(output.read_text())["traceEvents"]
    assert sum(r["name"] == "mochi.forward" for r in rows) == 10
    assert not any(r.get("args", {}).get("Input Dims") or r.get("args", {}).get("Concrete Inputs") for r in rows)
print("Real CPU Kineto capture, export and annotation smoke passed", torch.__version__)
