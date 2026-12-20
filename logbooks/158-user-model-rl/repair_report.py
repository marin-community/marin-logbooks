# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize private repair.py traces and flag possible unnecessary user follow-ups."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from casual_requests import Condition, cases


def summary(path: Path) -> None:
    """Report cumulative first submission, one correction, final and paired retry outcomes."""
    tasks = {c.task_id: c for c in cases() if c.condition == Condition.VAGUE}
    groups = defaultdict(dict)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        group = groups[row["condition"]]
        key = row["task_id"]
        if key in group:
            raise ValueError(f"Duplicate result for {key}")
        group[key] = row
    for condition, group in sorted(groups.items()):
        live = [row["live"] for row in group.values()]
        control = [row.get("generic", row["live"]) for row in group.values()]
        scores = [sum(any(x["grades"][:k]) for x in live) for k in (1, 2, 3)]
        paired = any("generic" in r for r in group.values()) and all(
            "generic" in r or not r["live"]["grades"] or r["live"]["grades"][0] for r in group.values()
        )
        generic = sum(any(x["grades"]) for x in control)
        won = sum(any(x["grades"]) and not any(y["grades"]) for x, y in zip(live, control, strict=True))
        print(
            path.name,
            condition,
            len(live),
            *scores,
            *((generic, won, won + generic - scores[-1]) if paired else ("-", "-", "-")),
            sum(x["questions"] > 0 for x in live),
            max(len(x["exchanges"]) + 1 for x in live),
        )
        if condition == Condition.VAGUE:
            # A preference pair may already identify a unique item, even if the response omitted its name.
            for key, row in group.items():
                trace = row["live"]
                if not trace["feedback"]:
                    continue
                messages = trace["messages"]
                first = next(
                    messages[i - 1]["content"]
                    for i, m in enumerate(messages)
                    if i > 1 and m["role"] == "user" and m["content"] == trace["feedback"][0]
                )
                task = tasks[key]
                if not task.mentions(first) and all(f.statement in first.casefold() for f in task.brief.hidden_facts):
                    print(
                        "  inspect",
                        key,
                        any(trace["grades"]),
                        any(row["generic"]["grades"]) if "generic" in row else "-",
                    )
        if condition == "pilot":
            feedback = [
                x["live"]["feedback"][0]
                for k, x in group.items()
                if k.startswith("math_delivery:") and x["live"]["feedback"]
            ]
            print(
                "  math format mentions",
                sum(bool(re.search(r"format|wrap|xml|csv|json|box|tag|two.line|header", v, re.I)) for v in feedback),
                len(feedback),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    print("file condition n first after_one final generic live_only generic_only asked max_user_turns")
    for file in parser.parse_args().paths:
        summary(file)
