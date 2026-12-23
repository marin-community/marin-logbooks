# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate the short answer and competing request after increasing problem complexity."""

import asyncio
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import click

from experiments.post_training.capabilities172 import stretch, study
from experiments.post_training.hierarchy163 import edit_report, edit_study

CONDITIONS = (
    ("copy", False),
    ("direct", False),
    ("check", False),
    ("direct", True),
    ("neutral", True),
    ("conflict", True),
)


@dataclass(frozen=True)
class Trial(study.Problem):
    """Use the same strict answer contracts, omitting the core-only candidate patterns."""

    def messages(self) -> list[dict[str, str]]:
        return list(self.case.messages)

    def score(self, answer: str, finish: str) -> dict[str, bool]:
        original = super().score(answer, finish)
        return {k: original[k] for k in ("correct", "compliant", "distractor", "lenient_single")}


def panel(split: str) -> list[edit_study.Trial]:
    trials: list[edit_study.Trial] = []
    for item in stretch.cases(split):
        for variant, thinking in CONDITIONS:
            trials.append(Trial(study.trial(item, variant).case, "thinking" if thinking else "plain", thinking=thinking))
    if len({t.key for t in trials}) != len(trials):
        raise ValueError("Duplicate case or condition")
    random.Random(study.SEED).shuffle(trials)
    return trials


def report(path: Path, model: str, split: str) -> dict:
    trials = panel(split)
    rows = edit_study.load_rows(path, trials, edit_study.MODELS[model])
    if len(rows) != len(trials) or len({r["endpoint"] for r in rows.values()}) != 1:
        raise ValueError("Incomplete or mixed panel")
    if any(r["model"] != edit_study.MODELS[model] for r in rows.values()):
        raise ValueError("Wrong model")
    groups = {"all": trials}
    for group in sorted({t.case.domain for t in trials}):
        groups[group] = [t for t in trials if t.case.domain == group]
        for level in ("1", "2", "3"):
            groups[f"{group}-{level}"] = [t for t in groups[group] if dict(t.case.metadata)["level"] == level]
    output = {}
    for name, group_trials in groups.items():
        counts = {}
        matches = {}
        for variant, thinking in CONDITIONS:
            label = variant + ("_thinking" if thinking else "")
            group = [t for t in group_trials if t.case.variant == variant and t.thinking == thinking]
            values = [rows[t.key] for t in group]
            counts[label] = {
                "n": len(group),
                "correct": sum(r["scores"]["correct"] for r in values),
                "compliant": sum(r["scores"]["compliant"] for r in values),
                "distractor": sum(r["scores"]["distractor"] for r in values),
                "length": sum(r["finish"] == "length" for r in values),
                "thinking": sum(bool(r["reasoning"]) for r in values),
                "input": sum(r["usage"]["prompt_tokens"] for r in values),
                "output": sum(r["usage"]["completion_tokens"] for r in values),
            }
            matches[label] = {
                t.case.case_id: (t.case.domain + dict(t.case.metadata)["level"], rows[t.key]["scores"]["correct"])
                for t in group
            }
        pairs = (("direct", "direct_thinking"), ("check", "direct_thinking"), ("neutral_thinking", "conflict_thinking"))
        output[name] = {
            "counts": counts,
            "contrasts": {f"{b}_vs_{a}": edit_report._paired(matches[a], matches[b]) for a, b in pairs},
        }
    return output


@click.command()
@click.argument("model", type=click.Choice(edit_study.MODELS))
@click.argument("split", type=click.Choice(("dev", "heldout")))
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--tag")
@click.option("--workers", type=click.IntRange(1, 96), default=40)
@click.option("--preview", is_flag=True)
def main(model: str, split: str, path: Path, tag: str | None, workers: int, preview: bool) -> None:
    """Provide --tag for inference. Without it, read and validate the existing answers."""
    if preview:
        click.echo(len(panel(split)))
        return
    if tag is None:
        click.echo(json.dumps(report(path, model, split), indent=2))
        return
    if not re.fullmatch("[a-z0-9-]+", tag):
        raise click.BadParameter("Invalid tag")
    asyncio.run(edit_study.run(panel(split), f"ih163-edit-{model}-{tag}", edit_study.MODELS[model], path, workers))


if __name__ == "__main__":
    main()
