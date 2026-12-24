# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Use earlier Snowball completions to define IFEval groups before scoring a different serving pass."""

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import click

from experiments.post_training.capabilities172 import (
    mechanisms,
    progress,
    transfer_client,
    transfer_eval,
    transfer_report,
)
from experiments.post_training.hierarchy163.edit_report import _interval

type Answers = Sequence[progress.Outcome]


def partition(first: Answers, second: Answers) -> dict[str, int]:
    """Assign a group using only the first two release decodes."""
    a, b = progress.by_case(first), progress.by_case(second)
    if a.keys() != b.keys() or not a:
        raise ValueError("Need two complete release passes over the same prompts")
    return {k: int(a[k].finish == "stop") + int(b[k].finish == "stop") for k in a}


def held_comparison(prior: dict[str, int], release: Answers, trained: Answers) -> dict:
    """Count gains and losses by earlier stopping frequency, retaining new timeouts."""
    left, right = progress.by_case(release), progress.by_case(trained)
    if left.keys() != prior.keys() or right.keys() != prior.keys():
        raise ValueError("All decodes must cover the same prompts")
    reports = {}
    for n in sorted(set(prior.values())):
        counts = Counter()
        deltas = []
        for key, times in sorted(prior.items()):
            if times != n:
                continue
            a, b = left[key], right[key]
            if a.stratum != b.stratum:
                raise ValueError("Inconsistent prompt strata")
            if any(v.correct and v.finish != "stop" for v in (a, b)):
                raise ValueError("Incomplete answer earned credit")
            both = a.finish == b.finish == "stop"
            delta = int(b.correct) - int(a.correct)
            deltas.append((a.stratum, delta))
            counts.update(
                release_pass=int(a.correct),
                candidate_pass=int(b.correct),
                release_stop=int(a.finish == "stop"),
                candidate_stop=int(b.finish == "stop"),
                both_stop=int(both),
                both_net=delta if both else 0,
                other_net=0 if both else delta,
                wins=int(delta == 1),
                losses=int(delta == -1),
                release_tokens=a.response_tokens,
                candidate_tokens=b.response_tokens,
            )
        reports[n] = {
            "prompts": len(deltas),
            **counts,
            "interval_95": _interval(deltas),
        }
    return reports


def _score(
    directory: Path, panel: transfer_eval.Panel, binding: transfer_client.Binding, source: Path
) -> list[progress.Outcome]:
    path = directory / f"{panel.name}.jsonl"
    sidecar = path.with_suffix(".handover.json")
    if sidecar.exists():
        endpoint = json.loads(sidecar.read_text())["destination"]
    else:
        with path.open() as stream:
            endpoint = json.loads(next(stream))["endpoint"]
    rows = transfer_client.load_rows(path, panel.tasks, binding, panel.budget, endpoint)
    if len(rows) != len(panel.tasks):
        raise ValueError(f"Incomplete panel in {directory}")
    scores, _ = transfer_report.score_instructions(rows, transfer_eval.instruction_cases(source))
    return scores["strict"]


@click.command()
@click.option("--ifeval", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option(
    "--release",
    nargs=3,
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    required=True,
    metavar="FIRST SECOND NEW",
)
@click.option("--policy", type=(str, str, str), multiple=True, required=True, metavar="NAME RECEIPT NEW")
def main(ifeval: Path, release: tuple[Path, Path, Path], policy: tuple[tuple[str, str, str], ...]) -> None:
    """Read two 4096-token release passes and evaluate on separate 4096- and 7168-token panels."""
    paths = [*release, *(Path(p) for _, _, p in policy)]
    if len({(p / "ifeval.jsonl").resolve() for p in paths}) != len(paths) or len({n for n, _, _ in policy}) != len(
        policy
    ):
        raise click.UsageError("Supply distinct evaluation paths and unique policy names")
    standard, longer = [p for p in mechanisms.prepare(ifeval) if p.name in ("ifeval", "extended")]
    base = transfer_eval.model(None)
    prior = partition(_score(release[0], standard, base, ifeval), _score(release[1], standard, base, ifeval))
    result = {}
    for panel in (standard, longer):
        new = _score(release[2], panel, base, ifeval)
        models = {}
        for name, receipt, path in policy:
            saved = _score(Path(path), panel, transfer_eval.model(Path(receipt)), ifeval)
            models[name] = held_comparison(prior, new, saved)
        result[panel.budget.max_completion_tokens] = models
    click.echo(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
