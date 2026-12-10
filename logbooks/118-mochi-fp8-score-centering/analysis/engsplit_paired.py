"""Paired per-task comparison of two eval-lite dumps (bf16 engine vs FP8 engine).

Usage: engsplit_paired.py <bf16 evals dir> <fp8 evals dir>

Each dir holds the per-family <family>.jsonl dumps of one evaluation (dumped_evals/<attempt>/global_step_N_evals/).
Per task: pass rate = mean score over its samples. pass@1 = mean over tasks. The paired difference is
fp8 - bf16 per task; SE = sd(diff) / sqrt(n_tasks). Family SE uses the family's tasks only.
"""

import glob
import json
import math
import os
import sys
from collections import defaultdict


def load(directory: str) -> dict[str, dict]:
    tasks: dict[str, dict] = defaultdict(lambda: {"scores": [], "length": 0, "family": None})
    for path in glob.glob(os.path.join(directory, "*.jsonl")):
        family = os.path.basename(path)[: -len(".jsonl")]
        if family == "aggregated_results":
            continue
        if family.startswith("https:"):
            family = "AIME24"
        for line in open(path):
            row = json.loads(line)
            task = tasks[row["task_id"]]
            task["family"] = family
            task["scores"].append(float(row["score"] or 0.0))
            task["length"] += row.get("stop_reason") == "length"
    return dict(tasks)


def summary(diffs: list[float]) -> tuple[float, float]:
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else float("nan")
    return mean, sd / math.sqrt(n)


def main() -> None:
    bf16, fp8 = load(sys.argv[1]), load(sys.argv[2])
    common = sorted(set(bf16) & set(fp8))
    print(f"tasks: bf16 {len(bf16)}, fp8 {len(fp8)}, paired {len(common)}")
    samples = {name: sum(len(t["scores"]) for t in d.values()) for name, d in (("bf16", bf16), ("fp8", fp8))}
    lengths = {name: sum(t["length"] for t in d.values()) for name, d in (("bf16", bf16), ("fp8", fp8))}
    print(f"samples: {samples}; length-stop fraction: "
          + ", ".join(f"{k} {lengths[k] / samples[k]:.3f}" for k in samples))
    rate = {name: {k: sum(t["scores"]) / len(t["scores"]) for k, t in d.items()} for name, d in (("bf16", bf16), ("fp8", fp8))}
    by_family: dict[str, list[str]] = defaultdict(list)
    for task_id in common:
        by_family[bf16[task_id]["family"]].append(task_id)
    print("| family | n | pass@1 bf16 | pass@1 fp8 | fp8 - bf16 | SE |")
    print("|---|---|---|---|---|---|")
    for family in sorted(by_family) + ["ALL"]:
        ids = common if family == "ALL" else by_family[family]
        diffs = [rate["fp8"][t] - rate["bf16"][t] for t in ids]
        mean, se = summary(diffs)
        pb = sum(rate["bf16"][t] for t in ids) / len(ids)
        pf = sum(rate["fp8"][t] for t in ids) / len(ids)
        print(f"| {family} | {len(ids)} | {pb:.3f} | {pf:.3f} | {mean:+.3f} | {se:.3f} |")


if __name__ == "__main__":
    main()
