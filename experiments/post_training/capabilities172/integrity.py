# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit original Snowball completion IDs independently of the release state machine."""

import hashlib
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, pairwise
from pathlib import Path

import click
from tokenizers import Tokenizer
from verifyit.modes.extract import BOXED, brace_end

from . import practice_report, release_practice
from .marker_policy import DIRECT, THINK
from .release_meter import END_THINK, START_THINK, Usage

MARKERS = (START_THINK, END_THINK)
LONG_ALGEBRA = 512
ARMS = ("boxperiod", "release", "boxpeak", "maskmarkers", "maskclose", "barebox")


@dataclass(frozen=True)
class Boundary:
    usage: Usage
    positions: tuple[int, ...]
    errors: tuple[int, ...]
    mode_ok: bool
    complete_spans: int

    @property
    def bounds(self) -> tuple[int, int]:
        if self.errors:
            return 0, self.usage.generated - len(self.positions)
        return self.usage.reasoning, self.usage.reasoning


def inspect_ids(tokens: list[int], finish: str, thinking: bool) -> Boundary:
    """Use gaps between consecutive marker positions, including any unfinished suffix."""
    positions = tuple(i for i, token in enumerate(tokens) if token in MARKERS)
    marks = tuple(tokens[i] for i in positions)
    errors = tuple(i for i, previous in zip(positions, (END_THINK, *marks), strict=False) if tokens[i] == previous)
    stops = (*positions[1:], len(tokens))
    interior = sum(stop - i - 1 for i, stop in zip(positions, stops, strict=False) if tokens[i] == START_THINK)
    usage = Usage(
        len(tokens),
        interior,
        1,
        int(interior > 0),
        int(marks[-1:] == (START_THINK,)),
        int(bool(errors)),
        int(finish == "length"),
    )
    mode_ok = (marks == MARKERS and positions[0] == 0 and interior > 0) if thinking else not marks
    complete_spans = sum(pair == MARKERS for pair in pairwise(marks))
    return Boundary(usage, positions, errors, mode_ok, complete_spans)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_receipt(root: Path) -> None:
    files = {p.name: digest(p.read_bytes()) for p in root.iterdir()}
    expected = (root.parent / f"practice-{root.name}.verified").read_text().strip()
    if digest(json.dumps(files, sort_keys=True).encode()) != expected:
        raise ValueError("Capture changed since verification")


def response(root: Path, index: int) -> dict:
    return json.loads((root / f"{index}.json").read_bytes())["response"]


def first_box_stop(tokens: list[int], tok: Tokenizer) -> int | None:
    """Return the shortest original ID prefix containing the first balanced box."""
    text = tok.decode(tokens, skip_special_tokens=False)
    start = text.find(BOXED)
    while start >= 0:
        end = brace_end(text, start + len(BOXED))
        if end >= 0:
            prefix = text[: end + 1]
            return bisect_left(
                range(len(tokens) + 1),
                True,
                key=lambda n: tok.decode(tokens[:n], skip_special_tokens=False).startswith(prefix),
            )
        start = text.find(BOXED, start + len(BOXED))
    return None


def audit(root: Path, reference: Path, panel: list[dict], tok: Tokenizer) -> list[practice_report.Result]:
    """Verify the official records and emit only grouped diagnostics."""
    verify_receipt(root)
    rows = practice_report.read_arm(root, panel, tok)
    groups = defaultdict(Counter)
    for i, (item, result) in enumerate(zip(panel, rows, strict=True)):
        data = response(root, i)
        base = response(reference, i)
        prompt = data["prompt_token_ids"]
        thinking = item["family"] == "algebra"
        header = THINK if thinking else DIRECT
        if (
            prompt != base["prompt_token_ids"]
            or len(prompt) != result.prompt_tokens
            or set(MARKERS).intersection(prompt)
            or prompt[: len(header)] != header
        ):
            raise ValueError("Unexpected rendered prompt")
        (choice,) = data["choices"]
        tokens = choice["token_ids"]
        check = inspect_ids(tokens, choice["finish_reason"], thinking)
        if check.usage != result.usage:
            raise ValueError("Official and independent counts differ")
        stratum = "malformed" if check.errors else "unclosed" if check.usage.unclosed else "complete"
        stats = groups[item["family"], stratum]
        stats.update(
            n=1,
            correct=int(result.correct),
            empty=int(result.empty),
            unclosed=check.usage.unclosed,
            cutoff=check.usage.cutoffs,
            generated=len(tokens),
            mode_ok=int(check.mode_ok),
            mode_mismatch=int(not check.mode_ok),
            multiple_spans=int(check.complete_spans > 1),
            missing_open=int(thinking and START_THINK not in tokens),
            direct_open=int(not thinking and START_THINK in tokens),
            nested_replies=int(any(tokens[j] == START_THINK for j in check.errors)),
            orphan_replies=int(any(tokens[j] == END_THINK for j in check.errors)),
            low=check.bounds[0],
            high=check.bounds[1],
        )
        if thinking and tokens[0] == START_THINK:
            end = tokens.index(END_THINK) if END_THINK in tokens else len(tokens)
            interior = tok.decode(tokens[1:end], skip_special_tokens=False)
            stats["inner_box"] += int(r"\boxed{" in interior)
            stats["period_before_close"] += int(interior.endswith("}.") and end < len(tokens))
        if not thinking:
            text = tok.decode(tokens, skip_special_tokens=False)
            stats["multiple_boxes"] += int(text.count(r"\boxed{") > 1)
        stop = first_box_stop(tokens, tok)
        if stop is not None:
            stats["boxed"] += 1
            stats["generated_after_box"] += len(tokens) - stop
            if thinking and check.mode_ok and stop < check.positions[1]:
                stats["interior_after_box"] += check.positions[1] - stop
        for j in check.errors:
            before = tok.decode(tokens[:j], skip_special_tokens=False)
            after = tok.decode(tokens[j + 1 :], skip_special_tokens=False)
            kind = "nested" if tokens[j] == START_THINK else "orphan"
            stats[kind] += 1
            stats[kind + "_newline"] += int(before.endswith("\n"))
            stats[kind + "_prior_box"] += int(r"\boxed{" in before)
            stats[kind + "_next_box"] += int(after.startswith(r"\boxed{"))
        if check.errors:
            stats["from_first_error"] += len(tokens) - check.errors[0]
        if thinking and check.positions:
            stats["starts_open"] += int(tokens[0] == START_THINK)
    for key, group in sorted(groups.items()):
        print(root.name, *key, dict(group))
    print(
        root.name,
        "all",
        practice_report.summary(rows),
        "range",
        tuple(sum(g[k] for g in groups.values()) for k in ("low", "high")),
    )
    return rows


def compare(left: Path, right: Path, before: list[practice_report.Result], after: list[practice_report.Result]):
    """Separate local changes at illegal IDs from variation before the error."""
    paired = practice_report.paired(before, after)
    print(left.name, right.name, "gained", paired["gained"], "lost", paired["lost"])
    groups = defaultdict(Counter)
    for i, (a, b) in enumerate(zip(before, after, strict=True)):
        first = response(left, i)["choices"][0]
        second = response(right, i)["choices"][0]
        old, new = first["token_ids"], second["token_ids"]
        thinking = i < release_practice.ITEMS
        errors = inspect_ids(old, first["finish_reason"], thinking).errors
        key = ("algebra" if thinking else "gsm", "malformed" if errors else "other")
        at_error = False
        if errors:
            j = errors[0]
            at_error = len(new) > j and old[:j] == new[:j] and old[j] != new[j]
        groups[key].update(
            n=1,
            identical=int(old == new),
            diverged_at_error=int(at_error),
            at_error_change=(len(new) - len(old)) if at_error else 0,
            old_correct=int(a.correct),
            new_correct=int(b.correct),
            gained=int(b.correct and not a.correct),
            lost=int(a.correct and not b.correct),
            generated_change=len(new) - len(old),
        )
    for key, group in sorted(groups.items()):
        print(*key, dict(group))


@click.command()
@click.argument("practice", type=click.Path(path_type=Path))
@click.argument("tokenizer", type=click.Path(path_type=Path))
@click.argument("additional", nargs=-1, type=click.Path(path_type=Path))
def main(practice: Path, tokenizer: Path, additional: tuple[Path, ...]):
    raw = (practice / "practice.jsonl").read_bytes()
    release_practice.prompts(raw)
    if digest(tokenizer.read_bytes()) != practice_report.TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer")
    panel = list(map(json.loads, raw.splitlines()))
    tok = Tokenizer.from_file(str(tokenizer))
    reference = practice / "boxperiod"
    arms = [reference, *additional] if additional else [practice / arm for arm in ARMS]
    results = [audit(root, reference, panel, tok) for root in arms]
    if additional:
        # Freeze membership on the archived boxperiod responses before comparing other arms.
        algebra = results[0][: release_practice.ITEMS]
        for label, indices in (
            ("long", [i for i, r in enumerate(algebra) if r.usage.generated > LONG_ALGEBRA]),
            ("short", [i for i, r in enumerate(algebra) if r.usage.generated <= LONG_ALGEBRA]),
        ):
            for arm, rows in zip(arms, results, strict=True):
                subset = [rows[i] for i in indices]
                print(arm.name, label, len(indices), practice_report.summary(subset))
        for left, right in combinations(range(len(arms)), 2):
            compare(arms[left], arms[right], results[left], results[right])


if __name__ == "__main__":
    main()
