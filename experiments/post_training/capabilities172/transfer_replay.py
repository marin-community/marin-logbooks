# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay private transfer captures and emit only aggregate practice evidence."""

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import partial
from pathlib import Path

import click
from rigging.filesystem.storage_path import StoragePath

from . import release_practice, transfer_collect, transfer_grade, transfer_turn
from .booking import _unique
from .release_meter import END_THINK, Usage
from .transfer_turn import End


@dataclass(frozen=True)
class Case:
    usage: tuple[Usage, ...]
    grade: transfer_grade.Grade | None = None
    end: End | None = None
    repeated: int = 0
    fraction_probe: str | None = None

    @property
    def correct(self) -> bool:
        return self.grade.correct if self.grade else self.end == End.SUCCESS


@dataclass
class Capture:
    root: Path
    model: str
    unread: set[str]

    def read(self, name: str) -> dict:
        if name not in self.unread:
            raise ValueError("Missing or reused capture file")
        self.unread.remove(name)
        return json.loads((self.root / name).read_bytes(), object_pairs_hook=_unique)

    def response(self, namespace: str, slot: int, options: dict) -> dict:
        """Bind each claim and saved response to the request reconstructed at this turn."""
        identity = {"model": self.model, "index": slot, "request": release_practice.request_hash(options)}
        claim = self.read(f"{namespace}/{slot}.claim")
        record = self.read(f"{namespace}/{slot}.json")
        response = record.pop("response")
        if claim != identity or record != identity or response["model"] != self.model:
            raise ValueError("Request or model mismatch")
        return response


def fraction_probe(visible: str, target: str) -> str:
    """Locate a matching unsigned TeX magnitude without granting any additional credit."""
    expected = abs(Fraction(target))
    found = False
    for match in re.finditer(r"\\(?:d|t)?frac\{([0-9]{1,80})\}\{([0-9]{1,80})\}", visible):
        numerator, denominator = map(int, match.groups())
        if denominator and Fraction(numerator, denominator) == expected:
            found = True
            if not visible[match.end() :].strip(" \t\r\n}.$\\])"):
                return "terminal_magnitude"
    return "earlier_magnitude" if found else "no_match"


def single(
    capture: Capture, panel: transfer_collect.Panel, index: int, label: dict, scorer: transfer_grade.Scorer
) -> Case:
    options = panel.options[index]
    response = capture.response("single", index, options)
    usage = transfer_turn.measured(response, panel.prompts[index], options["max_tokens"])
    choice = response["choices"][0]
    if choice["finish_reason"] == "tool_calls" or choice["message"].get("tool_calls"):
        raise ValueError("Unexpected single-turn tool call")
    tokens = choice["token_ids"]
    start = len(tokens) - tokens[::-1].index(END_THINK) if END_THINK in tokens else 0
    stop = len(tokens) - int(tokens[-1] in transfer_turn.EOS)
    visible = panel.tokenizer.decode(tokens[start:stop], skip_special_tokens=False)
    grade = transfer_grade.grade(label, visible, choice["finish_reason"], usage, scorer)
    probe = None
    if label["form"] == "Fraction":
        probe = (
            "unfinished"
            if usage.unclosed or usage.malformed or usage.cutoffs
            else fraction_probe(visible, label["target"])
        )
    return Case((usage,), grade=grade, fraction_probe=probe)


def replay(
    root: Path, model: str, job: str, panel: transfer_collect.Panel, labels: list[dict], scorer: transfer_grade.Scorer
) -> dict[str, list[Case]]:
    """Require a complete capture of one expected worker session, including unsuccessful cases."""
    if len(labels) != len(panel.options):
        raise ValueError("Expected one label per request")
    files = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    capture = Capture(root, model, files)
    if capture.read("started.json") != {"job": job, "model": model}:
        raise ValueError("Wrong capture origin")
    cases = [single(capture, panel, i, row, scorer) for i, row in enumerate(labels)]
    for index, episode in enumerate(panel.episodes):
        result = transfer_turn.play(index, episode, panel.tokenizer, partial(capture.response, "state"))
        if capture.read(f"episodes/{index}.json") != json.loads(json.dumps(asdict(result))):
            raise ValueError("Episode summary differs from replay")
        cases.append(Case(result.usage, end=result.end, repeated=result.repeated))

    families = {}
    offset = 0
    previous = None
    for name, size in panel.study.groups.items():
        window = capture.read(f"{name}.json")
        if previous is not None and previous != window["before"]:
            raise ValueError("Gap between counter windows")
        group = cases[offset : offset + size]
        counts = [turn for case in group for turn in case.usage]
        totals = release_practice.verify_counts(window["before"], window["after"], counts)
        if totals != window["totals"]:
            raise ValueError("Incorrect stored family totals")
        previous = window["after"]
        families[name] = group
        offset += size
    if capture.unread or offset != len(cases):
        raise ValueError("Unaccounted records")
    return families


def costs(cases: list[Case]) -> dict:
    turns = [turn for case in cases for turn in case.usage]
    malformed = sum(t.malformed for t in turns)
    return {
        "cases": len(cases),
        "requests": len(turns),
        "generated": sum(t.generated for t in turns),
        "last_turn_generated": sum(c.usage[-1].generated for c in cases),
        "reasoning": None if malformed else sum(t.reasoning for t in turns),
        "cutoffs": sum(t.cutoffs for t in turns),
        "malformed": malformed,
        "unclosed": sum(t.unclosed for t in turns),
    }


def summary(cases: list[Case]) -> dict:
    result = {**costs(cases), "correct": sum(c.correct for c in cases)}
    result["success_generated"] = sum(t.generated for c in cases if c.correct for t in c.usage)
    probes = Counter(c.fraction_probe for c in cases if c.fraction_probe)
    if probes:
        result["fraction_probe"] = probes
    grades = [c.grade for c in cases if c.grade is not None]
    if grades:
        result.update(
            extracted=sum(g.extracted for g in grades),
            literal=sum(g.literal for g in grades),
            signed_unchecked=sum(g.signed_equal is None for g in grades),
            signed_checked=sum(g.signed_equal is not None for g in grades),
            signed_correct=sum(g.signed_equal is True for g in grades),
        )
    else:
        result.update(
            terminal=Counter(c.end for c in cases),
            repeated=sum(c.repeated for c in cases),
            first_turn_boundary_failures=sum(c.end == End.BOUNDARY and len(c.usage) == 1 for c in cases),
            malformed_first_turns=sum(c.usage[0].malformed for c in cases),
        )
    return result


def compare(left: list[Case], right: list[Case]) -> dict:
    """Keep all failures in each arm and report shared successes separately."""
    pairs = list(zip(left, right, strict=True))
    joint = [(a, b) for a, b in pairs if a.correct and b.correct]
    return {
        "release": summary(left),
        "candidate": summary(right),
        "gained": sum(b.correct and not a.correct for a, b in pairs),
        "lost": sum(a.correct and not b.correct for a, b in pairs),
        "joint_release": costs([a for a, _ in joint]),
        "joint_candidate": costs([b for _, b in joint]),
    }


CAPTURE = (click.Path(path_type=Path, exists=True, file_okay=False), str, str)


@click.command()
@click.argument("inputs", type=click.Path(path_type=Path, exists=True))
@click.argument("labels", type=click.Path(path_type=Path, exists=True))
@click.argument("scorer", type=click.Path(path_type=Path, exists=True))
@click.option("--study", type=click.Choice(list(transfer_collect.STUDIES)), default="transfer")
@click.option("--release", type=CAPTURE, required=True)
@click.option("--candidate", type=CAPTURE)
def report(inputs: Path, labels: Path, scorer: Path, study: str, release: tuple, candidate: tuple | None):
    """Supply each capture as a directory, expected model and expected coordinator job."""
    panel = transfer_collect.prepare(StoragePath(str(inputs)), study)
    rows = json.loads(transfer_collect.verify(labels.read_bytes(), panel.study.labels))
    grade = transfer_grade.load_nupa(scorer)
    baseline = replay(*release, panel, rows, grade)
    if candidate:
        if release[0].samefile(candidate[0]) or release[2] == candidate[2]:
            raise ValueError("Require distinct captures and jobs")
        other = replay(*candidate, panel, rows, grade)
        result = {k: compare(v, other[k]) for k, v in baseline.items()}
    else:
        result = {k: summary(v) for k, v in baseline.items()}
    click.echo(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    report()
