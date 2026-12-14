# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Classify only retained names. Durations can overlap even within one family."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

from .profile_report import checked_report

LABELS = {
    "nvjet_sm100_": "nvjet_gemm_candidate",
    "vllm::act_and_mul_kernel": "activation_multiply",
    "flip_kernel_impl": "flip",
    "gpu_index_kernel": "index",
    "_causal_conv1d_update_kernel": "short_conv",
    "direct_copy_kernel_cuda": "copy",
    "memcpy32_post": "copy",
    "sbtopk::gatherTopK": "top_k",
    "bitonicSortKVInPlace": "sort",
    "fused_add_rms_norm": "rms_norm",
}


def retained_activity(reports, fingerprint, arm):
    """Summarize retained kernel durations per step with zeros for missing names."""
    checked_report(reports, fingerprint, arm)
    ranks = []
    for host in reports:
        for gpu in host["gpu"]:
            by_family = Counter()
            kernels = gpu["top_kernel_activity_us"]
            if len(kernels) != 24 or gpu["steps"] != 6:
                raise ValueError("Expected 24 retained names and six interior steps")
            for category, name, duration in kernels:
                if not math.isfinite(duration) or duration < 0:
                    raise ValueError("Invalid duration")
                if category != "unclassified":
                    continue
                label = next((value for part, value in LABELS.items() if part in name), "other")
                by_family[label] += duration / (1000 * gpu["steps"])
            by_family["total_retained"] = by_family.total()
            ranks.append(by_family)
    return {
        key: dict(mean=mean(rank[key] for rank in ranks), median=median(rank[key] for rank in ranks))
        for key in sorted(set().union(*ranks))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("tp1", "tp2"))
    parser.add_argument("fingerprint")
    parser.add_argument("receipts", type=Path, nargs=4)
    args = parser.parse_args()
    hosts = [json.loads(path.read_bytes()) for path in args.receipts]
    print(json.dumps(retained_activity(hosts, args.fingerprint, args.arm), allow_nan=False))
