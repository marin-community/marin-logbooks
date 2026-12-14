# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize a per-device Kineto trace. Keep only names of CUDA kernels and aggregate durations."""

from collections import Counter
from statistics import median

START = 128
STEPS = 10
TRIM = 2


def is_decode(output):
    counts = output.num_scheduled_tokens
    return bool(counts) and not output.scheduled_new_reqs and all(n == 1 for n in counts.values())


def stats(numbers):
    if not numbers:
        return None
    return dict(n=len(numbers), median=median(numbers), maximum=max(numbers), total=sum(numbers))


def family(name, sampling, tp):
    label = name.lower().replace("_", "")
    if sampling:
        return "sampler"
    if any(k in label for k in ["alltoall", "reducescatter", "allgather"]):
        return "collective_gather_scatter_or_a2a"
    if any(k in label for k in ["allreduce", "oneshot", "twoshot", "multimem"]):
        if tp > 1 and any(k in label for k in ["customallreduce", "vllm::", "flashinfer::", "oneshot", "twoshot"]):
            return "tp_reduce_candidate"
        return "collective_reduce"
    if any(k in label for k in ["nccl", "nvshmem", "pynccl"]):
        return "collective_unknown"
    if any(
        k in label
        for k in [
            "flashattention",
            "pagedattention",
            "batchdecode",
            "batchprefill",
            "fmha",
            "flashfwd",
            "flashattn",
            "attentionkernel",
            "splitkv",
            "xqa",
            "mla::",
        ]
    ):
        return "attention"
    if any(k in label for k in ["dispatch", "combinekernel", "deepep", "moeall2all", "moecomm"]):
        return "expert_exchange_candidate"
    if any(
        k in label for k in ["router", "topksoftmax", "topksigmoid", "moealign", "moeunpermute", "moepermute", "moesum"]
    ):
        return "routing"
    if any(k in label for k in ["fusedmoe", "moegemm", "groupedgemm"]):
        return "expert_compute"
    if any(k in label for k in ["gemm", "gemv", "cutlass", "cublas", "matmul"]):
        return "other_matmul"
    if any(k in label for k in ["gumbel", "sampling", "toppkernel"]):
        return "sampler"
    return "unclassified"


def partition(intervals, begin, end):
    """Partition the wall timeline into idle, one active family or mixed overlap."""
    events = [(begin, 0, ""), (end, 0, "")]
    for a, b, k in intervals:
        if min(b, end) > max(a, begin):
            events.extend(((max(a, begin), 1, k), (min(b, end), -1, k)))
    active = Counter()
    by_family = Counter()
    overlap = 0.0
    last = begin
    for t, delta, k in sorted(events):
        if t > last:
            if active.total() > 1:
                overlap += t - last
            category = "idle" if not active else next(iter(active)) if len(active) == 1 else "mixed_overlap"
            by_family[category] += t - last
        active[k] += delta
        if active[k] == 0:
            del active[k]
        last = t
    assert abs(sum(by_family.values()) - (end - begin)) < 0.01 and not active
    return dict(by_family), overlap


def analyze(trace, tp):
    events = [r for r in trace["traceEvents"] if r.get("ph") == "X" and r.get("dur", 0) > 0]
    # Kineto also projects each annotation to one GPU span per stream under the same name.
    # Only CPU user annotations define worker windows or contain host sampler launches.
    markers = {}
    for name in ("mochi.forward", "mochi.sampler"):
        counts = Counter(r.get("cat") for r in events if r["name"] == name)
        markers[name] = {
            "cpu": counts["user_annotation"],
            "gpu": counts["gpu_user_annotation"],
            "other": sum(counts.values()) - counts["user_annotation"] - counts["gpu_user_annotation"],
        }
    annotations = [r for r in events if r.get("cat") == "user_annotation"]
    forward = sorted((r for r in annotations if r["name"] == "mochi.forward"), key=lambda r: r["ts"])
    if len(forward) != STEPS:
        raise ValueError(f"Expected {STEPS} CPU worker forwards, got {len(forward)}. Marker counts {markers}")
    # Use interior CPU boundaries in the shared Kineto clock. The result is a per-rank time slice.
    begin = forward[TRIM]["ts"]
    end = forward[STEPS - TRIM]["ts"]
    samples = [(r["tid"], r["ts"], r["ts"] + r["dur"]) for r in annotations if r["name"] == "mochi.sampler"]
    sampling = set()
    graph_launch = []
    for r in events:
        if r.get("cat") not in ("cuda_runtime", "cuda_driver"):
            continue
        if "graphlaunch" in r["name"].lower():
            graph_launch.append(r["ts"])
        corr = r.get("args", {}).get("correlation")
        if corr is not None and any(t == r["tid"] and a <= r["ts"] < b for t, a, b in samples):
            sampling.add(corr)
    spans = []
    devices = set()
    names = Counter()
    matched = 0
    for r in events:
        cat = r.get("cat")
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        a, b = r["ts"], r["ts"] + r["dur"]
        if a >= end or b <= begin:
            continue
        device = r["args"]["device"]
        devices.add(device)
        if cat == "kernel":
            is_sampler = r["args"].get("correlation") in sampling
            matched += int(is_sampler)
            group = family(r["name"], is_sampler, tp)
            names[(group, r["name"][:220])] += min(b, end) - max(begin, a)
        else:
            group = "copy_or_set"
        spans.append((a, b, group))
    if len(devices) != 1 or not names:
        raise ValueError(
            f"Expected one CUDA device with kernel events, got {len(devices)} devices and {len(names)} kernels"
        )
    totals, overlap = partition(spans, begin, end)
    inner = forward[TRIM : STEPS - TRIM]
    return dict(
        steps=len(inner),
        marker_counts=markers,
        wall_us=end - begin,
        device=next(iter(devices)),
        gpu_us=totals,
        overlapped_us=overlap,
        graph_launch_calls=sum(begin <= t < end for t in graph_launch),
        forwards_with_graph_launch=sum(any(f["ts"] <= t < f["ts"] + f["dur"] for t in graph_launch) for f in inner),
        cpu_forward_us=stats([f["dur"] for f in inner]),
        cpu_sample_us=stats([b - a for _, a, b in samples if begin <= a < end]),
        kernel_activity_count=len(spans),
        sampler_correlations=matched,
        trace_events=len(events),
        top_kernel_activity_us=[(category, name, us) for (category, name), us in names.most_common(24)],
    )
