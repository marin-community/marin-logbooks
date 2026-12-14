# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ask how much warm throughput comes from prompts that both arms actually trained."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .by_outcome import counts
from .measure import SAMPLES, read, response_records
from .overlap import audited_groups


def warm(root: Path, steps: int):
    source, groups, _ = audited_groups(root, steps)
    cfg = read(root / "resolved.yaml")["config"]
    assert steps == cfg["skyrl"]["trainer"]["max_steps"]
    seen = set()
    seconds = 0
    prompts = {}
    for step, batch in groups.items():
        trace = read(root / "trace" / f"train-{step}.json")
        metrics = read(root / "trace" / f"metrics-train-{step}.json")["metrics"]
        by_id = defaultdict(list)
        for raw, row in zip(trace["rows"], response_records(trace, batch, step), strict=True):
            by_id[row["family"], raw["uid"]].append(row)
        assert len(by_id) == sum(source[2].values()) and not seen.intersection(by_id)
        seen.update(by_id)
        if step == 1:
            continue
        duration = metrics["timing/step"] - metrics["timing/step_wall/evaluation"]
        assert duration > 0
        seconds += duration
        step_loss = 0
        for key, rows in by_id.items():
            c = counts(rows)
            assert c["all"]["responses"] == SAMPLES
            assert c["all"]["loss_tokens"] == c["graded"]["loss_tokens"] + c["submission_failure"]["loss_tokens"]
            step_loss += c["all"]["loss_tokens"]
            prompts[key] = Counter(
                groups=1,
                loss=c["all"]["loss_tokens"],
                graded=c["graded"]["loss_tokens"],
                graded_nonzero=c["graded"]["nonzero_tokens"],
                graded_responses=c["graded"]["responses"],
                failures=c["submission_failure"]["responses"],
            )
        assert step_loss == metrics["policy/trained_tokens"]
    return source, dict(attempt=cfg["run"]["attempt_id"], seconds=seconds, prompts=prompts)


def partition(arm, shared):
    """Keep the entire warm time for every subset. Their per-second rates add to the total."""
    result = dict(attempt=arm["attempt"], seconds=arm["seconds"])
    prompts = arm["prompts"]
    assert shared <= prompts.keys()
    for name, keys in (("shared", shared), ("exclusive", prompts.keys() - shared)):
        totals = Counter()
        families = defaultdict(Counter)
        for key in keys:
            totals.update(prompts[key])
            families[key[0]].update(prompts[key])
        result[name] = dict(
            counts=totals,
            by_family=families,
            per_second={k: v / arm["seconds"] for k, v in totals.items()},
        )
    return result


def pairs(arms):
    assert len(arms) >= 2
    assert len({a["attempt"] for _, a in arms.values()}) == len(arms)
    result = {}
    for x, y in combinations(arms, 2):
        sx, a = arms[x]
        sy, b = arms[y]
        assert sx == sy and len(a["prompts"]) == len(b["prompts"])
        shared = a["prompts"].keys() & b["prompts"].keys()
        result[f"{x}_vs_{y}"] = {x: partition(a, shared), y: partition(b, shared)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=2, action="append", required=True, metavar=("NAME", "ATTEMPT_DIR"))
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    data = {name: warm(Path(root), args.steps) for name, root in args.arm}
    assert len(data) == len(args.arm)
    print(json.dumps(pairs(data), allow_nan=False, indent=2, sort_keys=True))
