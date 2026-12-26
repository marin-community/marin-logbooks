# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the Git trees recorded for the matched Belay pairs without running candidate code."""

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import yaml
from replay import NOISE, belay, verdict

RUN_SPEC = re.compile(r"experiments/belay/runs/[^/]+\.yaml")
COMMIT = re.compile(r"[a-f0-9]{7,40}")


def changed_paths(left: str, right: str) -> list[str]:
    """Compare recorded endpoints directly. Require both abbreviated hashes to resolve locally."""
    if not (COMMIT.fullmatch(left) and COMMIT.fullmatch(right)):
        raise ValueError("Unexpected registry revision")
    return subprocess.check_output(
        ["git", "diff", "--no-ext-diff", "--no-renames", "--name-only", left, right, "--"], text=True
    ).splitlines()


def audit(folder: Path) -> dict[str, object]:
    """Partition matched trials by whether changes extend beyond Belay run definitions."""
    trials = {}
    for path in folder.glob("X*.yaml"):
        item = yaml.safe_load(path.read_text())
        for trial in item.get("trials") or []:
            key = (item["id"], trial["id"])
            assert key not in trials
            trials[key] = trial
    pairs = belay(folder)["pairs"]
    counts = Counter()
    transitions = Counter()
    details = []
    for idea, early, late, x, y, *_ in pairs:
        a = trials[idea, early]["commit"]
        b = trials[idea, late]["commit"]
        paths = changed_paths(a, b)
        other = [p for p in paths if not RUN_SPEC.fullmatch(p)]
        group = "other_changes" if other else "specs_only" if paths else "identical"
        counts[group] += 1
        transition = f"{verdict(x, NOISE)} -> {verdict(y, NOISE)}"
        transitions[f"{group}: {transition}"] += 1
        details.append([idea, early, late, a, b, group, transition, other])
    return {"counts": dict(counts), "transitions": dict(transitions), "pairs": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    inputs = parser.parse_args().inputs
    print(json.dumps(audit(inputs / "registry"), sort_keys=True, indent=2))
