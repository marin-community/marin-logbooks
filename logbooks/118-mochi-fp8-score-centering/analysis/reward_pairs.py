"""Paired per-update training reward and mismatch: score-centering arm against the two seed-3 controls.

Usage: reward_pairs.py SC.jsonl FP8_CONTROL.jsonl BF16_CONTROL.jsonl
Each file has one JSON object of logged training metrics per update, in update order.
The controls ran 120 updates; only their first 60 are compared.
"""

import json
import statistics
import sys

REWARD = "loss/avg_final_rewards"
KL = "policy/mismatch/pooled/kl_k1"
CYCLE = "async/performance/cycle_seconds"
UPDATES = 60


def load(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f][:UPDATES]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


arms = {"sc": load(sys.argv[1]), "fp8": load(sys.argv[2]), "bf16": load(sys.argv[3])}
print("updates per arm:", {name: len(rows) for name, rows in arms.items()})
for label, key, digits in (("reward", REWARD, 4), ("kl_k1", KL, 5), ("cycle_seconds", CYCLE, 1)):
    print(label)
    for start in range(0, UPDATES, 10):
        window = {name: round(mean([r[key] for r in rows[start : start + 10]]), digits) for name, rows in arms.items()}
        print(f"  u{start + 1}-{start + 10}: {window}")
    print("  u1-60:", {name: round(mean([r[key] for r in rows]), digits) for name, rows in arms.items()})
    print("  u31-60:", {name: round(mean([r[key] for r in rows[30:]]), digits) for name, rows in arms.items()})
for other in ("fp8", "bf16"):
    for label, window in (("u1-60", slice(0, 60)), ("u31-60", slice(30, 60))):
        diffs = [a[REWARD] - b[REWARD] for a, b in zip(arms["sc"][window], arms[other][window], strict=True)]
        sd = statistics.stdev(diffs)
        print(f"paired reward sc - {other} {label}: mean {mean(diffs):+.4f} sd {sd:.4f} sem {sd / len(diffs) ** 0.5:.4f}")
print("sum of cycle hours:", {name: round(sum(r[CYCLE] for r in rows) / 3600, 2) for name, rows in arms.items()})
