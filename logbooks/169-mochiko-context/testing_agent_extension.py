# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from .agent_long import CAPS, QWEN, mean_paths, parent_path
from .agent_score import PANEL_DIGEST
from .interpolate import Endpoint
from .temporal_mean import TemporalMean


def _session(i):
    # The selected sessions have unequal call counts and a dominating
    # repository. Each contains one excluded call right below the boundary.
    if i < 43:
        n = 28 if i < 12 else 27
        sizes = [3] + [700] * n
        if i == 0:
            sizes[1] += 28_457
        histories = [65_535, *range(65_536, 65_536 + n)]
        if i < 2:
            histories[-1] = 98_304
        return str(2 * i), i % 20, sizes, histories
    # Extra short sessions only for the original 495-session reference.
    extra_calls = 16_386 - 1173 - 43
    count, rem = divmod(extra_calls, 495 - 43)
    size, remainder = divmod(6_968_299 - 849_557 - 43 * 3, extra_calls)
    sizes = [size] * (count + (i - 43 < rem))
    if i == 43:
        sizes[0] += remainder
    uid = 2 * (i - 43) + 1 if i < 86 else i
    return str(uid), i % 66, sizes, list(range(1, len(sizes) + 1))


def score_file(root, branch="direct", step=None, *, prior=False, fault=None):
    """Generate a score artifact with the frozen cohort counts on synthetic calls."""
    qwen = branch == "qwen"
    path = root / f"{branch}-{step}-{prior}-{fault}.jsonl"
    meta = {"checkpoint": QWEN if qwen else parent_path(branch)}
    if step is not None:
        sources = tuple(Endpoint(p, "digest", "master_params") for p in mean_paths(branch, step))
        meta = TemporalMean(sources).metadata()
    rows = []
    for i in range(495 if prior else 43):
        uid, repo, sizes, histories = _session(i)
        if fault == "moved" and i == 0:
            sizes[1] -= 1
            sizes[2] += 1
        for cap in (("65k",) if prior else CAPS):
            bpb = 0.875 if qwen else 1.0
            gain = 0.125 + 0.25 * (repo == 0) + 0.125 * qwen + 0.0625 * (step is not None)
            bits = [n * (bpb if cap == "65k" else bpb - gain) for n in sizes]
            if i < 43:
                bits[0] = 1000 if cap == "65k" else 0
            if prior and i == 0:
                bits[0] += 16
                bits[1] += 0.03125
                bits[2] -= 0.03125
            row = dict(
                **meta,
                source="argument",
                dataset_hash=PANEL_DIGEST,
                repo=repo,
                uid=uid,
                stage="qwen" if qwen else "ctx65k" if prior else "ctx262k",
                size="2B" if qwen else "d2048",
                qk=None if qwen else 1.48,
                log_scaling_n_floor=None if qwen else 16384,
                log_scaling_alpha=None if qwen else 0.2,
                log_scaling_power=None if qwen else 1,
                max_logit_change=0,
                condition=cap,
                tokens=110_000 + qwen,
                argument_tokens=5000 + qwen + (fault == "tokens"),
                call_bytes=sizes,
                common_history=histories,
                call_bits=bits,
            )
            if not prior:
                row.update(stride=CAPS[cap] // 2, min_common_history=65536, causal_probe_cap=65536)
            if fault == "stride" and cap == "65k":
                row["stride"] = 65536
            if fault == "missing" and i == 0 and cap == "262k":
                continue
            if fault == "causal" and i == 1:
                row["max_logit_change"] = 0.0012
            rows.append(json.dumps(row) + "\n")
    path.write_text("".join(reversed(rows) if qwen else rows))
    return path
