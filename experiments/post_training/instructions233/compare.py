# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare complete, precommitted panels. Reserve this command for the frozen candidate."""

import json
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from statistics import mean

import click
import numpy as np

from experiments.post_training.instructions233 import (
    client,
    collect,
    compact,
    confirmation,
    exemplars,
    freeze,
    meaning,
    reminder,
    screen,
)

# Published before evaluating the models, logbook 5558d025533ebe38ea8a6fba0223f725edcca62c.
COMMITMENTS = {
    screen.Prompt.NATIVE: "406de398bcdf9b2679b9be7723f56a3ca6971cf2352845f33e89f11a779bdac2",
    screen.Prompt.DECIDE: "c05fad853a7e87c05e8f9365834660c489cc47a9a5b747b9d9750eceda36b601",
    screen.Prompt.REVIEW: "3890d81d9bc3440dad1aac1b555af5d097d9b194ce38f8b15f55db012986e763",
}


@dataclass(frozen=True)
class Problem:
    accept: confirmation.Outcome
    keep: confirmation.Outcome
    plain: confirmation.Outcome

    @property
    def joint(self) -> bool:
        return self.accept.solved and self.keep.solved


def problems(cases: list[confirmation.Case], rows: dict) -> dict[tuple, Problem]:
    """Require each side and its plain control exactly once, including incomplete answers."""
    if len(rows) != len(cases):
        raise ValueError("Partial evaluation")
    cells = {}
    for case in cases:
        label = "plain" if case.task.id.startswith("plain/") else ("accept" if case.selected else "keep")
        group = cells.setdefault((case.domain, case.skill, case.index), {})
        if label in group:
            raise ValueError("Duplicate decision")
        group[label] = confirmation.score(case, rows[case.task.id])
    return {key: Problem(**cell) for key, cell in cells.items()}


def summary(panel: dict[tuple, Problem], domains: tuple[str, ...] = tuple(confirmation.Domain)) -> dict:
    records = list(panel.values())
    attempts = [attempt for p in records for attempt in (p.accept, p.keep)]
    return {
        "joint": mean(int(p.joint) for p in records),
        "plain": mean(int(p.plain.solved) for p in records),
        "apply": mean(int(p.accept.solved) for p in records),
        "keep": mean(int(p.keep.solved) for p in records),
        "preserve": mean(int(a.retained) for a in attempts),
        "unfinished": sum(a.stopped for a in attempts),
        "mean_tokens": mean(a.tokens for a in attempts),
        "by_skill": {s: mean(int(p.joint) for (_, skill, _), p in panel.items() if s == skill) for s in screen.Skill},
        "by_domain": {d: mean(int(p.joint) for (domain, _, _), p in panel.items() if d == domain) for d in domains},
    }


def comparison(
    baseline: dict[tuple, Problem],
    candidate: dict[tuple, Problem],
    *,
    domains: tuple[str, ...] = tuple(confirmation.Domain),
) -> dict:
    """Resample entire problems within each domain and skill, maintaining model pairing."""
    if baseline.keys() != candidate.keys():
        raise ValueError("Panel identities differ")
    if {k[0] for k in baseline} != set(domains) or len(domains) != len(set(domains)):
        raise ValueError("Unexpected or duplicate domain")
    before, after = summary(baseline, domains), summary(candidate, domains)
    rng = np.random.default_rng(23331)
    estimates = np.zeros((10000, 2))
    wins = losses = 0
    for domain in domains:
        for skill in screen.Skill:
            keys = [key for key in sorted(baseline) if key[:2] == (domain, skill)]
            diffs = np.array(
                [
                    [
                        int(candidate[k].joint) - int(baseline[k].joint),
                        int(candidate[k].plain.solved) - int(baseline[k].plain.solved),
                    ]
                    for k in keys
                ]
            )
            wins += int((diffs[:, 0] == 1).sum())
            losses += int((diffs[:, 0] == -1).sum())
            draw = rng.integers(0, len(keys), size=(len(estimates), len(keys)))
            estimates += diffs[draw].sum(axis=1)
    lower, upper = np.quantile(estimates / len(baseline), [0.025, 0.975], axis=0)
    error_reduction = (after["joint"] - before["joint"]) / (1 - before["joint"]) if before["joint"] < 1 else None
    ratio = after["mean_tokens"] / before["mean_tokens"]
    gates = {
        "joint": after["joint"] >= 0.8,
        "failure_reduction": (
            5 * (wins - losses) >= 2 * sum(not p.joint for p in baseline.values()) and before["joint"] < 1
        ),
        "improvement": bool(lower[0] > 0),
        "plain": bool(lower[1] >= -0.02),
        "skills": min(after["by_skill"].values()) >= 0.70,
        "selective_change": min(after["apply"], after["keep"], after["preserve"]) >= 0.95,
        "token_cost": ratio <= 1.25,
    }
    return dict(
        baseline=before,
        candidate=after,
        wins=wins,
        losses=losses,
        relative_error_reduction=error_reduction,
        token_ratio=ratio,
        joint_delta_interval=[lower[0], upper[0]],
        plain_delta_interval=[lower[1], upper[1]],
        panel_gates=gates,
    )


class Presentation(StrEnum):
    ORIGINAL = "original"
    REPEAT = "repeat"
    GROUP = "compact"
    GROUP_REPEAT = "compact-repeat"
    MEANING = "meaning"
    FIRST = "first"
    SCOPE = "scope"
    BINDING = "binding"
    VALIDATION = "validation"


def present(case: confirmation.Case, presentation: Presentation) -> confirmation.Case:
    """Keep the original control identity and target when changing how a conversation is rendered."""
    if presentation == Presentation.ORIGINAL:
        return case
    if presentation in (Presentation.FIRST, Presentation.SCOPE, Presentation.BINDING, Presentation.VALIDATION):
        task = exemplars.illustrate(case.task, exemplars.Position(presentation.value))
    elif presentation == Presentation.MEANING:
        task = meaning.check(case.task)
    elif presentation == Presentation.REPEAT:
        task = reminder.remind(case.task, reminder.Strategy.REPEAT)
    else:
        task = compact.compact(case.task, compact.Layout(presentation.value))
    return replace(case, task=replace(case.task, messages=task.messages))


def verified_cases(key: Path, prompt: screen.Prompt, presentation: Presentation) -> list[confirmation.Case]:
    cases = freeze.cases(key.read_text().strip(), prompt, 50)
    if freeze.verify(cases)["digest"] != COMMITMENTS[prompt]:
        raise ValueError("Panel differs from published commitment")
    return [present(case, presentation) for case in cases]


def offline(cases: list[confirmation.Case], model: str, endpoint: str, path: Path) -> dict[tuple, Problem]:
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    rows = client.load_rows(path, [c.task for c in cases], binding, collect.BUDGET, endpoint)
    return problems(cases, rows)


@click.command()
@click.argument("key", type=click.Path(path_type=Path, exists=True))
@click.option("--prompt", type=click.Choice([prompt.value for prompt in COMMITMENTS]), required=True)
@click.option("--presentation", type=click.Choice([v.value for v in Presentation]), required=True)
@click.option("--baseline-prompt", type=click.Choice([p.value for p in COMMITMENTS]))
@click.option("--baseline-presentation", type=click.Choice([v.value for v in Presentation]))
@click.option("--baseline", type=(str, click.Path(path_type=Path, exists=True)), required=True, metavar="ENDPOINT FILE")
@click.option(
    "--candidate",
    type=(click.Choice(collect.CHECKPOINTS), str, click.Path(path_type=Path, exists=True)),
    required=True,
    metavar="MODEL ENDPOINT FILE",
)
def main(
    key: Path,
    prompt: str,
    presentation: str,
    baseline_prompt: str | None,
    baseline_presentation: str | None,
    baseline: tuple[str, Path],
    candidate: tuple[str, str, Path],
):
    """Use the same presentation unless a separate release control was specified."""
    reference = baseline_presentation or presentation
    before = verified_cases(key, screen.Prompt(baseline_prompt or prompt), Presentation(reference))
    after = verified_cases(key, screen.Prompt(prompt), Presentation(presentation))
    result = comparison(offline(before, "snowball", *baseline), offline(after, *candidate))
    result.update(
        baseline_prompt=baseline_prompt or prompt,
        candidate_prompt=prompt,
        baseline_presentation=reference,
        candidate_presentation=presentation,
    )
    click.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
