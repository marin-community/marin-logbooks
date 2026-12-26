# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-evaluate three published choices offline. No proposal has access to a held-out repeat."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

EP64_SHA = "f03c6fd08cdf229ce5ef8154d4b48722cffd23f10baf3c6507ec50b857eeaa1b"
POINTS_SHA = "e34dd22d3fb33d92529b9dfcfe636323eccfdca2513794de281a741fb8cb24a6"
NOISE = 0.005
SHORTLIST = 3


def checked_text(path: Path, digest: str) -> str:
    """Refuse a different upstream snapshot."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected revision for {path.name}")
    return data.decode()


def ledger(path: Path) -> dict[str, Any]:
    """Contrast numeric and status-based selection with the later human adjudication."""
    lines = checked_text(path, EP64_SHA).splitlines()
    records = list(csv.DictReader((line for line in lines if not line.startswith("#")), delimiter="\t"))
    # Manual annotations tied to the frozen document, not a general log parser. Lines 6, 15, 20-24 and 33.
    numeric = [r for r in records if r["metric"] != "-"]
    by_id = {r["iteration"]: r for r in numeric}
    assert len(numeric) == len(by_id)
    ids = list(by_id)
    regimes = {
        "before_rebase": ids[ids.index("1") : ids.index("13")],
        "after_rebase_before_store_switch": ["13"],
        "legacy_store": ids[ids.index("14") :],
    }
    assert ids == ["0", *itertools.chain.from_iterable(regimes.values())]
    snapshot: dict[str, Any] = {}
    for regime, keys in regimes.items():
        fastest = max(keys, key=lambda k: float(by_id[k]["metric"]))
        kept = [k for k in keys if by_id[k]["status"] == "keep"]
        green = [k for k in kept if by_id[k]["guard"] == "pass"]
        reviewed = [k for k in kept if k != "6"]  # correction on line 15, final approval on line 33
        snapshot[regime] = {
            "timed": len(keys),
            "fastest": fastest,
            "numeric_rate": float(by_id[fastest]["metric"]),
            "status_keep": kept,
            "guard_and_keep": green,
            "reviewed_keeps": reviewed,
            "last_reviewed": reviewed[-1] if reviewed else None,
        }
    return {
        "rows": len(records),
        "status": dict(Counter(r["status"] for r in records)),
        "numeric": len(numeric),
        "regimes": snapshot,
    }


@dataclass(frozen=True)
class Checkpoint:
    label: str
    updates: int
    loss: float
    scores: tuple[float, float]
    series: str


def choice_set(rows: list[Checkpoint], visible: int) -> dict[str, Any]:
    """The development repeat selects a winner. Only that choice is looked up on the other repeat."""
    hidden = 1 - visible
    ordered = sorted(rows, key=lambda r: (r.loss, r.label))

    def winner(shortlist: tuple[Checkpoint, ...] | list[Checkpoint]) -> Checkpoint:
        return min(shortlist, key=lambda r: (-r.scores[visible], r.label))

    oracle = max(r.scores[hidden] for r in rows)
    policies = {
        "loss": ordered[0],
        "three": winner(ordered[:SHORTLIST]),
        "all": winner(ordered),
    }
    random_scores = [winner(xs).scores[hidden] for xs in itertools.combinations(rows, SHORTLIST)]
    assert len(random_scores) == math.comb(len(rows), SHORTLIST)
    full = policies["all"].scores[hidden]
    scores = {k: v.scores[hidden] for k, v in policies.items()}
    scores["random_three"] = statistics.fmean(random_scores)
    return {
        "visible": visible + 1,
        "picks": {k: v.label for k, v in policies.items()},
        "other_score": scores,
        "versus_all": {k: v - full for k, v in scores.items()},
        "oracle_gap": {k: oracle - v for k, v in scores.items()},
        "hindsight": oracle,
        "random_triples": len(random_scores),
        "sensitivity_k1_to_5": [winner(ordered[:k]).scores[hidden] for k in range(1, min(5, len(rows)) + 1)],
        "loss_ranks_of_dev_winner": ordered.index(policies["all"]) + 1,
    }


def snowball(path: Path) -> dict[str, Any]:
    """Keep each seed/checkpoint as its own historical candidate, stratified by training duration."""
    rows = []
    for r in csv.DictReader(checked_text(path, POINTS_SHA).splitlines()):
        if r["panel"] != "micro":
            continue
        scores = (float(r["r1"]), float(r["r2"]))
        if abs(statistics.fmean(scores) - float(r["y"])) > 0.011:
            raise ValueError(f"Inconsistent rounded score: {r['label']}")
        rows.append(Checkpoint(r["label"], int(r["updates"]), float(r["x"]), scores, r["series"]))
    assert len(rows) == len({(r.updates, r.label) for r in rows}) == 32
    assert {r.updates for r in rows} == {150, 500}
    results = {}
    for u in (150, 500):
        cohort = [r for r in rows if r.updates == u]
        views = [choice_set(cohort, v) for v in (0, 1)]
        results[u] = {
            "n": len(cohort),
            "series": dict(Counter(r.series for r in cohort)),
            "directions": views,
            "mean": {k: statistics.fmean(v["other_score"][k] for v in views) for k in views[0]["other_score"]},
        }
    return results


def verdict(delta: float, noise: float) -> str:
    """The recipe-branch absolute Paloma rule, applied to already rounded public deltas."""
    if delta <= -noise:
        return "win"
    if delta >= noise:
        return "loss"
    return "noise"


@dataclass(frozen=True)
class Trial:
    identifier: str
    commit: str
    change: float
    steps: int
    run: str


def belay(folder: Path) -> dict[str, Any]:
    """Pair only named, unambiguous one-run speedrun trials. Preserve attrition before scoring."""
    files = sorted(folder.glob("X*.yaml"))
    assert len(files) == 311
    candidates: dict[tuple[str, ...], dict[str, list[Trial]]] = {}
    exclusions = Counter()
    protocols = Counter()
    for path in files:
        item = yaml.safe_load(path.read_text())
        for trial in item.get("trials") or []:
            if trial.get("rung") != "speedrun":
                continue
            protocol = trial.get("protocol")
            protocols[str(protocol)] += 1
            if protocol not in {"equal_steps", "fixed_time"}:
                exclusions["other_protocol"] += 1
                continue
            deltas = trial.get("delta")
            names = trial.get("wandb") or []
            if not isinstance(deltas, list) or len(deltas) != 1 or len(names) != 1 or deltas[0] is None:
                exclusions["missing_or_multi"] += 1
                continue
            baseline = str(trial.get("baseline", ""))
            if "seed 0)" not in baseline or "seed0" not in names[0]:
                exclusions["unconfirmed_seed_zero"] += 1
                continue
            if not all(trial.get(k) for k in ("commit", "variant", "steps", "id")) or "settings" not in trial:
                exclusions["incomplete_key"] += 1
                continue
            settings = json.dumps(trial["settings"], sort_keys=True)
            key = (item["id"], trial["variant"], settings, baseline)
            entry = candidates.setdefault(key, {"equal_steps": [], "fixed_time": []})
            entry[protocol].append(Trial(trial["id"], trial["commit"], float(deltas[0]), int(trial["steps"]), names[0]))

    pairing = Counter()
    pairs = []
    for key, stages in sorted(candidates.items()):
        steps, timed = stages["equal_steps"], stages["fixed_time"]
        if len(steps) != 1 or len(timed) != 1:
            pairing[f"{len(steps)} steps, {len(timed)} timed"] += 1
            continue
        a, b = steps[0], timed[0]
        if a.run == b.run:
            pairing["same_run"] += 1
            continue
        pairs.append((key[0], a, b))
    assert sum(pairing.values()) + len(pairs) == len(candidates)
    assert sum(protocols.values()) == sum(exclusions.values()) + sum(
        len(xs) for group in candidates.values() for xs in group.values()
    )

    def matrix(trials: list[tuple[str, Trial, Trial]], noise: float) -> dict[str, int]:
        return dict(Counter(f"{verdict(a.change, noise)} -> {verdict(b.change, noise)}" for _, a, b in trials))

    return {
        "files": len(files),
        "protocols": dict(protocols),
        "excluded_trials": dict(exclusions),
        "keys": len(candidates),
        "unpaired_keys": dict(pairing),
        "paired": len(pairs),
        "unique_ideas": len({p[0] for p in pairs}),
        "matrix": matrix(pairs, NOISE),
        "same_commit": matrix([p for p in pairs if p[1].commit == p[2].commit], NOISE),
        "near_boundary_excluded": matrix(
            [p for p in pairs if all(abs(abs(t.change) - NOISE) > 0.00011 for t in p[1:])], NOISE
        ),
        "pairs": [
            [idea, a.identifier, b.identifier, a.change, b.change, a.steps, b.steps, a.commit == b.commit]
            for idea, a, b in pairs
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    inputs = parser.parse_args().inputs
    print(
        json.dumps(
            {
                "ep64": ledger(inputs / "ledger.tsv"),
                "snowball": snowball(inputs / "points.csv"),
                "belay": belay(inputs / "registry"),
            },
            sort_keys=True,
            indent=2,
        )
    )
