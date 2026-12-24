# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay a constrained customer's choices using measured assistant continuations."""

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import click

from experiments.post_training.capabilities172 import booking_history as history
from experiments.post_training.capabilities172 import estimate_owner as owner
from experiments.post_training.capabilities172 import price_eval, progress, repair_eval, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation

CUSTOMERS = {"menu": 0, "reverse": 1}


@dataclass(frozen=True)
class Choice:
    action: str
    correct: bool
    owner_tokens: int
    assistant_tokens: int
    input_tokens: int
    finish: str


@dataclass(frozen=True)
class Trace:
    draft: repair_eval.Draft
    continuations: dict[repair_eval.Cue, dict]

    def select(self, action: str | None, row: dict | None = None) -> Choice:
        """Stop on acceptance, otherwise replay the exact matching feedback branch."""
        prompt = row["usage"]["prompt_tokens"] if row else 0
        completion = row["usage"]["completion_tokens"] if row else 0
        if action is None:
            return Choice("invalid", False, completion, 0, prompt, "invalid")
        if action == "accept":
            return Choice(action, self.draft.score.correct, completion, 0, prompt, "accepted")
        reply = self.continuations[repair_eval.Cue(action)]
        valid = reply["finish_reason"] == "stop" and not reply["flags"]["unclosed_think"]
        solved = valid and history.score(self.draft.task, reply["answer"]).correct
        return Choice(
            action,
            solved,
            completion,
            reply["usage"]["completion_tokens"],
            prompt + reply["usage"]["prompt_tokens"],
            reply["finish_reason"],
        )

    def customer(self, rows: dict, order: int) -> Choice:
        row = rows[owner.task(self.draft, order).id]
        action = owner.chosen(self.draft, order, row)
        return self.select(action.value if action is not None else None, row)


def traces(directory: Path, assistant: str, receipt: Path | None) -> list[Trace]:
    """Rebuild the bound histories and measured feedback branches."""
    binding = evaluation.model(receipt)
    spec = price_eval.panel("dev")
    raw = client.load_rows(
        directory / f"{assistant}-price-dev/price_dev.jsonl",
        spec.tasks,
        binding,
        spec.budget,
        f"ih172-{assistant}-prices",
    )
    if len(raw) != len(spec.tasks):
        raise ValueError("Incomplete first-answer panel")
    drafts = repair_eval.drafts(raw)
    plan = repair_eval.panel(drafts)
    followups = client.load_rows(
        directory / f"{assistant}-repair-dev/repair_dev.jsonl",
        plan.tasks,
        binding,
        plan.budget,
        f"ih172-{assistant}-revise",
    )
    if len(followups) != len(plan.tasks):
        raise ValueError("Incomplete revision panel")
    return [Trace(d, {cue: followups[repair_eval.followup(d, cue).id] for cue in repair_eval.Cue}) for d in drafts]


def matched_random(group: list[Trace], choices: list[Choice]) -> dict[str, float]:
    """Expected three-price passes if actions are drawn independently of each answer."""
    frequencies = defaultdict(Counter)
    for t, ch in zip(group, choices, strict=True):
        frequencies[t.draft.family, t.draft.price][ch.action] += 1
    uniform = defaultdict(list)
    matched = defaultdict(list)
    for t in group:
        counts = frequencies[t.draft.family, t.draft.price]
        possible = [a.value for a in owner.Action if t.select(a.value).correct]
        uniform[t.draft.case].append(len(possible) / len(owner.Action))
        matched[t.draft.case].append(sum(counts[a] for a in possible) / counts.total())
    return {
        "uniform": sum(math.prod(v) for v in uniform.values()),
        "matched": sum(math.prod(v) for v in matched.values()),
    }


def outcome(t: Trace, ch: Choice) -> progress.Outcome:
    return progress.Outcome(
        t.draft.case,
        t.draft.family,
        ch.correct,
        False,
        ch.finish,
        ch.input_tokens,
        ch.owner_tokens + ch.assistant_tokens,
    )


def score_group(group: list[Trace], rows: dict) -> dict:
    """Compare each menu and fixed policy on exactly the same assistant drafts."""
    if not group or len({t.draft.edit for t in group}) != 1:
        raise ValueError("Expected one nonempty edit group")
    fixed = ["accept", *(c.value for c in repair_eval.Cue)]
    policies = {key: [t.select(key) for t in group] for key in fixed}
    for label, order in CUSTOMERS.items():
        policies[label] = [t.customer(rows, order) for t in group]
    summary = {}
    joint = {}
    for label, choices in policies.items():
        counts = Counter()
        by_price = defaultdict(list)
        for t, ch in zip(group, choices, strict=True):
            before = t.draft.score.correct
            counts.update(
                n=1,
                started_correct=before,
                correct=ch.correct,
                repaired=not before and ch.correct,
                damaged=before and not ch.correct,
                wrong_accepted=not before and ch.action == "accept",
                correct_reopened=before and ch.action not in ("invalid", "accept"),
                valid_request=ch.action != "invalid",
                owner_tokens=ch.owner_tokens,
                assistant_tokens=ch.assistant_tokens,
                prompt_tokens=ch.input_tokens,
            )
            counts[ch.action] += 1
            by_price[t.draft.price].append(outcome(t, ch))
        if set(by_price) != set(price_eval.PRICES):
            raise ValueError("Each case requires three starting prices")
        joint[label] = progress.all_pass(by_price)
        summary[label] = dict(counts)
    joint["both"] = progress.all_pass({k: joint[k] for k in CUSTOMERS})
    agreed = sum(
        u.action != "invalid" and u.action == v.action
        for u, v in zip(policies["menu"], policies["reverse"], strict=True)
    )
    return {
        "details": summary,
        "scores": progress.describe_groups(joint),
        "agreement": agreed,
        "expected": {k: matched_random(group, policies[k]) for k in CUSTOMERS},
        "changes": {
            f"{x}_to_{y}": progress.paired(joint[x], joint[y])
            for x in ("rate", "retry", "accept", "verdict")
            for y in CUSTOMERS
        },
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--source", type=click.Path(path_type=Path, file_okay=False, exists=True), required=True)
@click.option("--format-receipt", type=click.Path(path_type=Path, dir_okay=False, exists=True), required=True)
@click.option("--endpoint", required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, source: Path, format_receipt: Path, endpoint: str, workers: int, mode: str) -> None:
    """Have the release act as customer on two assistants' estimates."""
    inputs = {"base": traces(source, "base", None), "format": traces(source, "format", format_receipt)}
    spec = owner.panel([t.draft for group in inputs.values() for t in group])
    rows = state_eval.collect_or_load(directory, [spec], evaluation.model(None), endpoint, workers, mode)
    if mode == "report":
        summary = {
            f"{a}/{edit}": score_group([t for t in group if t.draft.edit == edit], rows)
            for a, group in inputs.items()
            for edit in repair_eval.EDITS
        }
        (directory / f"{spec.name}.json").write_text(json.dumps(summary, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
