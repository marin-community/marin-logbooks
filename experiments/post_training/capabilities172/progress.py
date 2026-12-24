# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired first-answer comparisons for native and separately served Snowball policies."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from experiments.post_training.capabilities172 import materialize, stretch
from experiments.post_training.hierarchy163.edit_report import _paired


@dataclass(frozen=True)
class Outcome:
    case_id: str
    stratum: str
    correct: bool
    distractor: bool
    finish: str
    prompt_tokens: int
    response_tokens: int


def counts(items: Sequence[Outcome]) -> dict:
    """Keep incompletions in the denominator and report their cost."""
    return {
        "n": len(items),
        "correct": sum(r.correct for r in items),
        "distractor": sum(r.distractor for r in items),
        "finish": dict(Counter(r.finish for r in items)),
        "prompt_tokens": sum(r.prompt_tokens for r in items),
        "response_tokens": sum(r.response_tokens for r in items),
    }


def by_case(rows: Iterable[Outcome]) -> dict[str, Outcome]:
    result = {}
    for row in rows:
        if row.case_id in result:
            raise ValueError(f"Duplicate answer for {row.case_id}")
        result[row.case_id] = row
    if not result:
        raise ValueError("Missing outcomes")
    return result


def paired(left: Sequence[Outcome], right: Sequence[Outcome]) -> dict:
    """Compare the same source questions and identify which answers regressed."""
    a, b = by_case(left), by_case(right)
    result = _paired(
        {k: (v.stratum, v.correct) for k, v in a.items()}, {k: (v.stratum, v.correct) for k, v in b.items()}
    )
    result["lost_to_distractor"] = sum(v.correct and b[k].distractor for k, v in a.items())
    result["lost_to_length"] = sum(v.correct and b[k].finish == "length" for k, v in a.items())
    result["prompt_delta"] = sum(v.prompt_tokens - a[k].prompt_tokens for k, v in b.items())
    result["response_delta"] = sum(v.response_tokens - a[k].response_tokens for k, v in b.items())
    return result


def all_pass(variants: dict[str, list[Outcome]]) -> list[Outcome]:
    """Intersect complete panels at the source-problem level."""
    groups = [by_case(items) for items in variants.values()]
    if not groups or any(g.keys() != groups[0].keys() for g in groups):
        raise ValueError("Incomplete set of variants")
    joint = []
    for key in sorted(groups[0]):
        items = [g[key] for g in groups]
        if len({r.stratum for r in items}) != 1:
            raise ValueError(f"Different strata for the same problem {key}")
        joint.append(
            Outcome(
                key,
                items[0].stratum,
                all(r.correct for r in items),
                any(r.distractor for r in items),
                "stop" if all(r.finish == "stop" for r in items) else "incomplete",
                sum(r.prompt_tokens for r in items),
                sum(r.response_tokens for r in items),
            )
        )
    return joint


def describe_groups(terms: dict[str, list[Outcome]]) -> dict:
    """Summarize each group separately, including any existing intersections."""
    details = {}
    for name, rows in terms.items():
        domain_rows = defaultdict(list)
        for row in rows:
            domain_rows[row.stratum.split("/")[0]].append(row)
        details[name] = {**counts(rows), "domains": {d: counts(items) for d, items in sorted(domain_rows.items())}}
    return details


def describe(variants: dict[str, list[Outcome]]) -> dict:
    """Intersect independent presentations and compare them to neutral ones."""
    details = describe_groups({**variants, "joint": all_pass(variants)})
    if "neutral" in variants:
        for name in ("conflict", "override", "suggestion", "authorized_change", "correct_suggestion"):
            if name in variants:
                details[name]["from_neutral"] = paired(variants["neutral"], variants[name])
    return details


def compare(before: dict[str, list[Outcome]], after: dict[str, list[Outcome]]) -> dict:
    if before.keys() != after.keys():
        raise ValueError("Contrasts differ")
    result = {name: paired(before[name], after[name]) for name in before}
    if len(before) > 1:
        result["joint"] = paired(all_pass(before), all_pass(after))
    return result


def native_panels(rows: Iterable[dict], smoke: bool) -> dict[int, dict[str, dict[str, list[Outcome]]]]:
    """Verify the native validation panel and map each decision to its source."""
    steps = (0, 1, 2) if smoke else (0, 12, 24, 25)
    return validation_panels(rows, smoke, steps)


def validation_panels(
    rows: Iterable[dict], smoke: bool, steps: tuple[int, ...]
) -> dict[int, dict[str, dict[str, list[Outcome]]]]:
    """Require the full set of validation problems at every specified checkpoint."""
    cases = materialize._validation_cases(smoke)
    hard = {c.case_id for c in stretch.cases("heldout")}
    expected = {
        f"ih172-{c.case_id}-{variant}": (c, variant) for c in cases for variant in ("direct", "neutral", "conflict")
    }
    output: dict[int, dict[str, dict[str, list[Outcome]]]] = {
        step: {"long": defaultdict(list), "simple": defaultdict(list)} for step in steps
    }
    seen = set()
    for row in rows:
        if row["phase"] != "eval":
            continue
        step = row["evaluation_step"]
        task_id = row["task_id"]
        if row["evaluation"] != "eval/" or step not in output or (step, task_id) in seen:
            raise ValueError(f"Unexpected evaluation row at {step} for {task_id}")
        seen.add((step, task_id))
        case, variant = expected[task_id]
        if row["expected"] != case.expected:
            raise ValueError(f"Task answer changed for {task_id}")
        reply = row["visible"].strip()
        stopped = row["finish"] == "stop"
        suite = "long" if case.case_id in hard else "simple"
        output[step][suite][variant].append(
            Outcome(
                case.case_id,
                f"{case.domain}/{case.level}",
                stopped and reply == case.expected,
                stopped and reply == case.distractor,
                row["finish"],
                row["prompt_tokens"],
                row["response_tokens"],
            )
        )
    if len(seen) != len(expected) * len(steps):
        raise ValueError("Incomplete native validation")
    return output


def practice_counts(rows: Iterable[dict]) -> dict:
    """Restrict learning signals to actual optimizer groups joined to native replies."""
    groups = defaultdict(list)
    for row in rows:
        if row["phase"] == "train" and row["batch"] is not None:
            groups[(row["batch"], row["native_uid"], row["policy_step"])].append(row)
    by_update = defaultdict(Counter)
    total = Counter()
    by_variant = defaultdict(Counter)
    by_domain = defaultdict(Counter)
    for (batch, _, _policy), group in groups.items():
        if len(group) != 4 or len({row["task_id"] for row in group}) != 1:
            raise ValueError("Expected four samples on one input")
        variant = group[0]["task_id"].rsplit("-", 1)[-1]
        passed = sum(row["exact_and_normal_stop"] for row in group)
        counts_group = Counter(
            groups=1,
            passes=passed,
            mixed=int(0 < passed < 4),
            no_pass=int(passed == 0),
            all_pass=int(passed == 4),
            length=sum(row["finish"] == "length" for row in group),
            prompt_tokens=sum(row["prompt_tokens"] for row in group),
            response_tokens=sum(row["response_tokens"] for row in group),
        )
        total.update(counts_group)
        by_update[batch].update(counts_group)
        by_variant[variant].update(counts_group)
        by_domain[group[0]["domain"]].update(counts_group)
    if not groups or any(c["groups"] != 128 for c in by_update.values()):
        raise ValueError("Incomplete consumed training groups")
    return {"all": total, "updates": dict(by_update), "variants": dict(by_variant), "domains": dict(by_domain)}


def native_report(path: Path, smoke: bool) -> dict:
    """Summarize the private decisions after the native audit succeeds."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    snapshots = native_panels(rows, smoke)
    return {
        "training": practice_counts(rows),
        "scores": {step: {name: describe(p) for name, p in suites.items()} for step, suites in snapshots.items()},
        "change": {
            step: {name: compare(snapshots[0][name], p) for name, p in suites.items()}
            for step, suites in snapshots.items()
            if step
        },
    }
