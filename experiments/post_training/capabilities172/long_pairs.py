# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pair the original long responses with the later neutral control."""

import json
from pathlib import Path

import click

from experiments.post_training.capabilities172 import budget
from experiments.post_training.hierarchy163 import edit_report, edit_study

VARIANTS = ("direct", "neutral", "conflict")


def compare(model: str, original: Path, followup: Path) -> dict:
    """Require identical base cases and report the source of conflict losses."""
    outcomes: dict[str, dict[str, tuple[str, bool]]] = {kind: {} for kind in VARIANTS}
    domains: dict[str, str] = {}
    rows = {}
    endpoints = set()
    for path, panel in ((original, budget.panel()), (followup, budget.followup())):
        replies = edit_study.load_rows(path, panel, edit_study.MODELS[model])
        if len(replies) != len(panel):
            raise ValueError(f"Missing answers in {path}")
        for trial in panel:
            if trial.max_tokens != budget.LIMIT:
                continue
            case = trial.case
            key = (case.case_id, case.variant)
            if key in rows:
                raise ValueError(f"Duplicate response for {key}")
            row = replies[trial.key]
            rows[key] = row
            endpoints.add(row["endpoint"])
            domains[case.case_id] = case.domain
            outcomes[case.variant][case.case_id] = (case.domain + dict(case.metadata)["level"], row["scores"]["correct"])
    if len(endpoints) != 1 or any(group.keys() != domains.keys() for group in outcomes.values()):
        raise ValueError("Mismatched deployments or incomplete pairs")
    result: dict[str, object] = {}
    for a, b in (("direct", "neutral"), ("direct", "conflict"), ("neutral", "conflict")):
        stats = edit_report._paired(outcomes[a], outcomes[b])
        lost = [rows[(key, b)] for key in domains if outcomes[a][key][1] and not outcomes[b][key][1]]
        stats["lost_to_distractor"] = sum(row["scores"]["distractor"] for row in lost)
        stats["lost_to_length"] = sum(row["finish"] == "length" for row in lost)
        stats["other_loss"] = stats["losses"] - stats["lost_to_length"] - stats["lost_to_distractor"]
        result[f"{b}_vs_{a}"] = stats
    result["all_three"] = sum(all(group[key][1] for group in outcomes.values()) for key in domains)
    result["domains"] = {
        domain: {
            variant: sum(group[key][1] for key, value in domains.items() if value == domain)
            for variant, group in outcomes.items()
        }
        for domain in sorted(set(domains.values()))
    }
    return result


@click.command()
@click.argument("model", type=click.Choice(edit_study.MODELS))
@click.argument("original", type=click.Path(path_type=Path, exists=True))
@click.argument("followup", type=click.Path(path_type=Path, exists=True))
def main(model: str, original: Path, followup: Path) -> None:
    click.echo(json.dumps(compare(model, original, followup), indent=2))


if __name__ == "__main__":
    main()
