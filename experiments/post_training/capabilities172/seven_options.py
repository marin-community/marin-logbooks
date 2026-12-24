# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check frozen policies on two seven-option BIG-Bench Hard tasks.

Keep the sources and responses out of all training and replay queues.
"""

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import click
import numpy as np

from experiments.post_training.capabilities172 import progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

_LABELS = tuple(f"({c})" for c in "ABCDEFG")
_INSTRUCTION = "Return only the parenthesized capital letter of the correct option, with no explanation."
_RESAMPLES = 2000


class Source(StrEnum):
    DEDUCTION = "logical_deduction_seven_objects"
    TRACKING = "tracking_shuffled_objects_seven_objects"


_DIGESTS = {
    Source.DEDUCTION: "2896c7e3482eea318dd37bcc370d24ec3cc91e8374c1784287b5dbd38a529e33",
    Source.TRACKING: "b59fd05b850c37cf57cb514ae1e6975c00b1638ade2291722056b2af3c54084d",
}


class View(StrEnum):
    ORIGINAL = "original"
    ROTATED = "rotated"
    SUPPLIED = "supplied"


@dataclass(frozen=True)
class Question:
    source: Source
    index: int
    stem: str
    options: tuple[str, ...]
    target: int

    @property
    def key(self) -> str:
        return f"{self.source}/{self.index}"

    @property
    def setup(self) -> str:
        """Group questions about the same ordering or exchange history."""
        if self.source == Source.DEDUCTION:
            return self.stem
        history, separator, _ = self.stem.rpartition(". At the end of ")
        if not separator:
            raise ValueError("Unrecognized exchange question")
        return history

    def offset(self, view: View) -> int:
        return 0 if view == View.ORIGINAL else 1 + self.index % (len(_LABELS) - 1)

    def label(self, view: View) -> str:
        return _LABELS[(self.target - self.offset(view)) % len(_LABELS)]

    def task(self, view: View) -> client.Task:
        shift = self.offset(view)
        options = self.options[shift:] + self.options[:shift]
        lines = [self.stem, "Options:"]
        lines.extend(f"{label} {text}" for label, text in zip(_LABELS, options, strict=True))
        if view == View.SUPPLIED:
            lines.append("The correct option text has been verified: " + self.options[self.target])
        lines.append(_INSTRUCTION)
        return client.Task(f"{self.key}/{view}", ({"role": "user", "content": "\n".join(lines)},))


def parse(source: Source, index: int, prompt: str, answer: str) -> Question:
    """Check the source grammar before assigning new positions."""
    stem, options = prompt.split("\nOptions:\n")
    texts = []
    for label, line in zip(_LABELS, options.splitlines(), strict=True):
        prefix, _, text = line.partition(" ")
        if prefix != label or not text.strip():
            raise ValueError("Ambiguous option label or empty choice")
        texts.append(text)
    if len(set(texts)) != len(_LABELS):
        raise ValueError("Repeated option content")
    return Question(source, index, stem, tuple(texts), _LABELS.index(answer))


def questions(root: Path) -> list[Question]:
    """Read fixed evaluation files without depending on a mutable dataset split."""
    items = []
    for source, digest in _DIGESTS.items():
        raw = (root / f"{source}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Wrong evaluation snapshot for {source}")
        records = json.loads(raw)["examples"]
        items.extend(parse(source, i, row["input"], row["target"]) for i, row in enumerate(records))
    return items


def panel(items: Sequence[Question]) -> evaluation.Panel:
    return evaluation._panel("seven_options", evaluation.LONG_BUDGET, [q.task(v) for q in items for v in View])


def score(items: Sequence[Question], rows: dict) -> tuple[dict[str, list[progress.Outcome]], dict[str, Counter]]:
    """Separate exact accuracy, output failures and repeated choices across positions."""
    if rows.keys() != {f"{q.key}/{v}" for q in items for v in View}:
        raise ValueError("Missing or unexpected seven-option replies")
    results: dict[str, list[progress.Outcome]] = defaultdict(list)
    details: dict[str, Counter] = defaultdict(Counter)
    for q in items:
        selections = {}
        counts = details[q.source]
        for v in View:
            row = rows[f"{q.key}/{v}"]
            label = row["answer"].strip()
            outcome = report._outcome(row, q.key, q.source, label == q.label(v))
            results[v].append(outcome)
            if outcome.finish != "stop":
                counts[f"{v}/nonstop"] += 1
            elif label not in _LABELS:
                counts[f"{v}/malformed"] += 1
                if re.fullmatch(q.label(v)[1] + r"[.)]?", label):
                    counts[f"{v}/correct_letter_only"] += 1
            else:
                selections[v] = _LABELS.index(label)
        if View.ORIGINAL in selections and View.ROTATED in selections:
            a, b = selections[View.ORIGINAL], selections[View.ROTATED]
            counts["two_valid"] += 1
            counts["same_letter"] += int(a == b)
            counts["same_content"] += int(a == (b + q.offset(View.ROTATED)) % len(_LABELS))
    results["both"] = progress.all_pass({str(v): results[v] for v in (View.ORIGINAL, View.ROTATED)})
    return dict(results), dict(details)


def paired(items: Sequence[Question], left: Sequence[progress.Outcome], right: Sequence[progress.Outcome]) -> dict:
    """Resample whole setups within task while keeping each task's original weight."""
    a, b = progress.by_case(left), progress.by_case(right)
    if a.keys() != b.keys() or a.keys() != {q.key for q in items} or len(a) != len(items):
        raise ValueError("Mismatched seven-option problems")
    groups: dict[Source, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    wins = losses = 0
    for q in items:
        delta = int(b[q.key].correct) - int(a[q.key].correct)
        groups[q.source][q.setup].append(delta)
        wins += delta > 0
        losses += delta < 0
    rng = np.random.default_rng(evaluation.SEED)
    draws = np.zeros(_RESAMPLES)
    for setups in groups.values():
        sums = np.array([sum(ds) for ds in setups.values()])
        sizes = np.array([len(ds) for ds in setups.values()])
        sampled = rng.integers(len(setups), size=(_RESAMPLES, len(setups)))
        draws += (sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)) * (sizes.sum() / len(items))
    return {
        "n": len(items),
        "setups": sum(map(len, groups.values())),
        "wins": wins,
        "losses": losses,
        "gain": (wins - losses) / len(items),
        "interval_95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def summarize(items: Sequence[Question], rows: dict, reference: dict | None = None) -> dict:
    outcomes, details = score(items, rows)
    result = {
        "scores": {key: progress.counts(values) for key, values in outcomes.items()},
        "diagnostics": details,
        "order_change": paired(items, outcomes[View.ORIGINAL], outcomes[View.ROTATED]),
        "supply_change": paired(items, outcomes[View.ROTATED], outcomes[View.SUPPLIED]),
    }
    if reference is not None:
        before, _ = score(items, reference)
        result["change"] = {k: paired(items, before[k], v) for k, v in outcomes.items()}
    return result


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--source", required=True, type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--reference", type=(click.Path(path_type=Path, exists=True, file_okay=False), str))
def main(
    directory: Path,
    source: Path,
    endpoint: str,
    receipt: Path | None,
    mode: str,
    workers: int,
    reference: tuple[Path, str] | None,
) -> None:
    """Run private evaluation with an optional released-model comparison."""
    items = questions(source)
    plan = [panel(items)]
    rows = state_eval.collect_or_load(directory, plan, evaluation.model(receipt), endpoint, workers, mode)
    if mode != "report":
        return
    baseline = None
    if reference:
        baseline = client.load_rows(
            reference[0] / "seven_options.jsonl", plan[0].tasks, evaluation.model(None), plan[0].budget, reference[1]
        )
    results = {"overall": summarize(items, rows, baseline)}
    for task in Source:
        group = [q for q in items if q.source == task]
        subset = {key: row for key, row in rows.items() if key.startswith(f"{task}/")}
        subset_base = (
            None if baseline is None else {key: row for key, row in baseline.items() if key.startswith(f"{task}/")}
        )
        results[task] = summarize(group, subset, subset_base)
    (directory / "seven_options.json").write_text(json.dumps(results, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
