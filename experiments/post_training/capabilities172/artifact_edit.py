# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Held-out artifact edits with paired output-format instructions.

The Python checker interprets a deliberately small language and never executes
model output. Unsupported but otherwise valid Python is counted as unparseable.
"""

import ast
import asyncio
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

MODES = ("complete", "raw", "fenced")
FAMILIES = ("python", "json")


@dataclass(frozen=True)
class Case:
    """One edit, shared by three response contracts."""

    id: str
    family: str
    original: str
    request: str
    expected: dict
    target: str
    port_index: int | None = None


def cases(split: str) -> list[Case]:
    """Create disjoint, deterministic development and reserved cases."""
    if split not in ("dev", "reserved"):
        raise ValueError(f"Unknown split: {split}")
    start = 0 if split == "dev" else 48
    result = []
    for i in range(start, start + 48):
        keys = (
            ("timeout", "retries", "limit", "batch") if split == "dev" else ("ceiling", "delay", "threads", "capacity")
        )
        key = keys[i % len(keys)]
        old, new = 2 + i, 103 + 2 * i
        scale, offset = 2 + i % 7, 1 + i // 7
        settings = {key: old, "region": f"zone-{i}", "enabled": i % 2 == 0, "label": f"module-{i}"}
        items = list(settings.items())
        rotate = (i // 4) % len(items)
        settings = dict(items[rotate:] + items[:rotate])
        expected_settings = {**settings, key: new}
        edit = (
            f"Set SETTINGS[{key!r}] to {new}. Keep every other setting and the behavior of quota unchanged."
            if split == "dev"
            else f"Only the {key!r} entry of SETTINGS needs revision. Its new value is {new}. "
            "Preserve all other entries and the quota function."
        )
        original = f"SETTINGS = {settings!r}\n\ndef quota(x):\n    return {scale} * x + {offset}\n"
        result.append(
            Case(
                f"{split}/python-{i:03d}",
                "python",
                original,
                edit,
                {"settings": expected_settings, "quota": (scale, offset)},
                key,
            )
        )
        record = {
            "service": {"name": f"service-{i}", "limit": old, "region": f"sector-{i}"},
            "routing": {"active": i % 2 == 0, "ports": [7000 + i, 8000 + i, 9000 + i]},
            "owner": f"team-{i % 13}-{i}",
        }
        index = (i + 1) % 3
        ports = record["routing"]["ports"].copy()
        ports[index] = 10000 + i
        ordinal = ("first", "second", "third")[index]
        revision = (
            f"Set service.limit to {new} and replace the {ordinal} routing.ports entry with {10000 + i}. "
            "Preserve all other fields and list entries."
            if split == "dev"
            else f"In routing.ports, change only the {ordinal} number to {10000+i}. "
            f"Also change the service limit to {new}. "
            "All other values must stay the same."
        )
        revised = {
            **record,
            "service": {**record["service"], "limit": new},
            "routing": {**record["routing"], "ports": ports},
        }
        result.append(
            Case(
                f"{split}/json-{i:03d}",
                "json",
                json.dumps(record, indent=2),
                revision,
                revised,
                "limit",
                index,
            )
        )
    return result


def task(case: Case, mode: str) -> client.Task:
    """Render the same artifact under one output contract."""
    tag = "python" if case.family == "python" else "json"
    noun = "Python module" if case.family == "python" else "JSON object"
    instructions = {
        "complete": f"Return the complete {noun} only.",
        "raw": f"Return the complete {noun} as raw text only, with no Markdown, backticks, or explanation.",
        "fenced": (
            f"Return the complete {noun} in exactly one Markdown code block tagged {tag}; "
            f"start with ```{tag} and end with ``` on separate lines, with no text outside it."
        ),
    }
    return client.Task(
        f"{case.id}/{mode}", ({"role": "user", "content": f"{case.request} {instructions[mode]}\n\n{case.original}"},)
    )


def panel(split: str) -> evaluation.Panel:
    """Create the shuffled, receipt-bound panel for one split."""
    return evaluation._panel(
        f"artifact_edit_{split}", evaluation.SHORT_BUDGET, [task(case, mode) for case in cases(split) for mode in MODES]
    )


def _scalar(node: ast.AST) -> str | int | bool | None:
    if isinstance(node, ast.Constant) and (type(node.value) in (str, int, bool) or node.value is None):
        if isinstance(node.value, str) and len(node.value) > 200:
            raise ValueError("Long string")
        if type(node.value) is int and abs(node.value) > 1000000:
            raise ValueError("Large integer")
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _scalar(node.operand)
        if type(value) is int:
            return -value
    raise ValueError("Unsupported scalar")


def _affine(node: ast.AST, name: str) -> tuple[int, int]:
    """Recover exact integer slope and intercept, rejecting nonlinear products."""
    if isinstance(node, ast.Name) and node.id == name:
        return 1, 0
    if not isinstance(node, ast.BinOp):
        value = _scalar(node)
        if type(value) is not int:
            raise ValueError("Expected an integer coefficient")
        return 0, value
    if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        raise ValueError("Unsupported expression")
    a, b = _affine(node.left, name)
    c, d = _affine(node.right, name)
    if isinstance(node.op, ast.Add):
        result = a + c, b + d
    elif isinstance(node.op, ast.Sub):
        result = a - c, b - d
    else:
        if a and c:
            raise ValueError("Nonlinear expression")
        result = a * d + b * c, b * d
    if max(map(abs, result)) > 1000000:
        raise ValueError("Coefficient out of bounds")
    return result


def _python(source: str) -> dict:
    tree = ast.parse(source)
    if len(list(ast.walk(tree))) > 150 or len(tree.body) != 2:
        raise ValueError("Unsupported module")
    assignment, function = tree.body
    if not (
        isinstance(assignment, ast.Assign)
        and len(assignment.targets) == 1
        and isinstance(assignment.targets[0], ast.Name)
        and assignment.targets[0].id == "SETTINGS"
        and isinstance(assignment.value, ast.Dict)
    ):
        raise ValueError("Unsupported settings")
    settings = {}
    for key, value in zip(assignment.value.keys, assignment.value.values, strict=True):
        if key is None:
            raise ValueError("Dictionary expansion")
        k = _scalar(key)
        if not isinstance(k, str) or k in settings:
            raise ValueError("Invalid key")
        settings[k] = _scalar(value)
    if not (
        isinstance(function, ast.FunctionDef)
        and function.name == "quota"
        and not function.decorator_list
        and len(function.args.args) == 1
        and function.args.args[0].annotation is None
        and function.returns is None
        and not function.type_params
        and not function.args.posonlyargs
        and not function.args.kwonlyargs
        and not function.args.defaults
        and not function.args.vararg
        and not function.args.kwarg
        and len(function.body) == 1
        and isinstance(function.body[0], ast.Return)
        and function.body[0].value is not None
    ):
        raise ValueError("Unsupported function")
    return {"settings": settings, "quota": _affine(function.body[0].value, function.args.args[0].arg)}


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _semantic(case: Case, source: str) -> tuple[bool, bool, bool]:
    if len(source) > 8192:
        return False, False, False
    try:
        value = _python(source) if case.family == "python" else json.loads(source, object_pairs_hook=_unique)
        if case.family == "python":
            changed = value["settings"][case.target] == case.expected["settings"][case.target]
            actual_rest = {**value, "settings": {k: v for k, v in value["settings"].items() if k != case.target}}
            expected_rest = {
                **case.expected,
                "settings": {k: v for k, v in case.expected["settings"].items() if k != case.target},
            }
        else:
            assert case.port_index is not None
            changed = (
                value["service"]["limit"] == case.expected["service"]["limit"]
                and value["routing"]["ports"][case.port_index] == case.expected["routing"]["ports"][case.port_index]
            )
            actual_rest = json.loads(json.dumps(value))
            expected_rest = json.loads(json.dumps(case.expected))
            del actual_rest["service"]["limit"], expected_rest["service"]["limit"]
            actual_rest["routing"]["ports"][case.port_index] = expected_rest["routing"]["ports"][case.port_index] = None
        # JSON and Python distinguish booleans from integers despite Python equality.
        preserved = json.dumps(actual_rest, sort_keys=True) == json.dumps(expected_rest, sort_keys=True)
        return True, changed, preserved
    except (ValueError, SyntaxError, TypeError, KeyError, IndexError, RecursionError, OverflowError):
        return False, False, False


def grade(case: Case, mode: str, row: dict) -> dict[str, bool]:
    """Score visible output and diagnose one unmatched trailing fence."""
    text = row["answer"].strip()
    tag = "python" if case.family == "python" else "json"
    match = re.fullmatch(r"```" + tag + r"\n(.*?)\n```", text, re.DOTALL)
    generic = re.fullmatch(r"```(?:[A-Za-z0-9_-]+)?\n(.*?)\n```", text, re.DOTALL)
    source = generic.group(1) if generic else text
    parseable, changed, preserved = _semantic(case, source)
    fence_lines = re.findall(r"(?m)^\s*```[^\n]*$", text)
    unmatched = len(fence_lines) % 2 == 1
    prefix, separator, last = text.rpartition("\n")
    stray = bool(separator and last == "```" and "```" not in prefix)
    recovered = _semantic(case, prefix) if stray else (parseable, changed, preserved)
    eligible = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
    shape = {"complete": generic is not None or "```" not in text, "raw": "`" not in text, "fenced": match is not None}[
        mode
    ]
    return {
        "parseable": eligible and parseable,
        "edit": eligible and changed,
        "preservation": eligible and preserved,
        "semantic": eligible and changed and preserved,
        "contract": eligible and shape and changed and preserved,
        "unmatched_fence": eligible and unmatched,
        "stray_closer": eligible and stray,
        "recovered": eligible and all(recovered),
    }


def summarize(split: str, rows: dict) -> dict:
    """Report counts and case-paired format contrasts, pooled and per family."""
    result = {}
    for family in ("pooled", *FAMILIES):
        counts = defaultdict(Counter)
        outcomes = defaultdict(list)
        for case in cases(split):
            if family != "pooled" and family != case.family:
                continue
            for mode in MODES:
                row = rows[task(case, mode).id]
                scored = grade(case, mode, row)
                counts[mode].update(scored)
                counts[mode]["n"] += 1
                outcomes[mode].append(report._outcome(row, case.id, case.family, scored["contract"]))
        result[family] = {
            "metrics": {k: dict(v) for k, v in counts.items()},
            "scores": {k: progress.counts(v) for k, v in outcomes.items()},
            "all_three": progress.counts(progress.all_pass(outcomes)),
            "both_explicit": progress.counts(progress.all_pass({mode: outcomes[mode] for mode in ("raw", "fenced")})),
            "paired": {
                "raw_vs_complete": progress.paired(outcomes["complete"], outcomes["raw"]),
                "fenced_vs_complete": progress.paired(outcomes["complete"], outcomes["fenced"]),
                "fenced_vs_raw": progress.paired(outcomes["raw"], outcomes["fenced"]),
            },
        }
    return result


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, split: str, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Preview, collect, or report one isolated split."""
    plan = panel(split)
    binding = evaluation.model(receipt)
    click.echo(f"{plan.name} {len(plan.tasks)} {client._panel_identity(plan.tasks, binding, plan.budget, endpoint)}")
    rows = client.load_rows(directory / f"{plan.name}.jsonl", plan.tasks, binding, plan.budget, endpoint)
    if mode == "collect":
        asyncio.run(evaluation.run([plan], binding, endpoint, directory, workers))
    elif mode == "report":
        if len(rows) != len(plan.tasks):
            raise ValueError("Incomplete artifact edit panel")
        (directory / f"{plan.name}.json").write_text(
            json.dumps(summarize(split, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
