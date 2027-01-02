# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify private early-finish captures and report only aggregate comparisons."""

import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import click
from tokenizers import Tokenizer

from . import breadth, breadth_report, early_finish, practice_report, release_practice
from .practice_report import Result
from .release_meter import count_output

PANEL_SHA = "1f5f353fbddf535ec056458d47a70bbed04a2cdb80a4ad76049347d6c42db79b"
PROMPTS_SHA = "e6fef8be8200090226bc4603477739ad17da0307fe12251a04ac1323f7a36115"
REPLAY_SHA = "70499689d968d3b49ab0107f5179ecd585e9d317aefc7be262b98bac64866d74"


def reconstruct(prompt: list[int], options: dict, response: dict) -> tuple[list[int], str]:
    """Charge the retained output, inserted close if present, and the full new suffix."""
    release_practice.check_continuation(options, response)
    if options["prompt"][: len(prompt)] != prompt:
        raise ValueError("Original prompt changed")
    retained = options["prompt"][len(prompt) :]
    choice = response["choices"][0]
    return retained + choice["token_ids"], choice["finish_reason"]


def read_baseline(directory: Path, rows: list[dict], prompts: list[list[int]], tok: Tokenizer) -> list[Result]:
    """Verify the two chat modes independently against their expected prompt IDs."""
    root = directory / "release"
    options = early_finish.packet(rows)["options"]
    panel = [{**r, "family": f"{mode}-{r['subject']}"} for mode in ("native", "direct") for r in rows]
    for i, prompt in enumerate(prompts):
        response = json.loads((root / f"{i}.json").read_bytes())["response"]
        if response["prompt_token_ids"] != prompt or len(prompt) != response["usage"]["prompt_tokens"]:
            raise ValueError("Wrong baseline prompt")
    return practice_report.read_arm(
        root,
        panel,
        tok,
        request_options=lambda _, i: options[i],
        score=breadth_report.grade,
        size=sum(early_finish.QUOTAS.values()),
    )


def read_pairs(
    directory: Path, rows: list[dict], prompts: list[list[int]], native: list[Result], tok: Tokenizer
) -> tuple[list[Result], list[Result], set[int], Counter[str]]:
    """Verify each independent suffix before counting the reconstructed answer."""
    packet = early_finish.continuations(directory)
    if hashlib.sha256(json.dumps(packet).encode()).hexdigest() != REPLAY_SHA:
        raise ValueError("Wrong continuation packet")
    root = directory / "resume" / "resume"
    model = json.loads((directory / "release" / "started.json").read_bytes())["model"]
    if json.loads((root / "started.json").read_bytes())["model"] != model:
        raise ValueError("Continuation used a different model")
    resumed, forced = native.copy(), native.copy()
    costs = Counter()
    offset = 0
    for subject, size in packet["groups"].items():
        counts = []
        for j in range(offset, offset + size):
            i = packet["indices"][j]
            options = packet["options"][j]
            identity = dict(index=j, model=model, request=release_practice.request_hash(options))
            claim = json.loads((root / f"{j}.claim").read_bytes())
            saved = json.loads((root / f"{j}.json").read_bytes())
            response = saved.pop("response")
            if claim != identity or saved != identity or response["model"] != model:
                raise ValueError("Wrong continuation identity")
            usage = release_practice.usage(response)
            counts.append(usage)
            tokens, finish = reconstruct(prompts[i], options, response)
            result = practice_report.score_output(
                rows[i], i, tokens, len(prompts[i]), count_output(tokens, finish), tok, True, breadth_report.grade
            )
            if j % 2:
                forced[i] = result
                costs["forced"] += usage.generated
            else:
                resumed[i] = result
                costs["resumed"] += usage.generated
        metrics = json.loads((root / f"{subject}.json").read_bytes())
        if release_practice.verify_counts(metrics["before"], metrics["after"], counts) != metrics["totals"]:
            raise ValueError("Stored continuation totals disagree")
        offset += size
    return resumed, forced, set(packet["indices"]), costs


def comparison(arms: dict[str, list[Result]], indices: list[int]) -> dict:
    """Compare complete aligned question sets, including the separate direct header."""
    selected = {key: [arm[i] for i in indices] for key, arm in arms.items()}
    result = {key: practice_report.summary(values) for key, values in selected.items()}
    pairs = {}
    for a, b in combinations(selected, 2):
        stats = practice_report.paired_results(selected[a], selected[b])
        pairs[f"{a}-{b}"] = dict(
            gained=stats["gained"], lost=stats["lost"], joint={a: stats["joint_release"], b: stats["joint_worked"]}
        )
    return dict(n=len(indices), arms=result, pairs=pairs)


def clean_reply(row: Result) -> bool:
    return not (row.usage.malformed or row.usage.unclosed or row.usage.cutoffs or row.empty)


def hindsight(arms: dict[str, list[Result]]) -> dict:
    """Bound selection across the four draws and separately with the original chat header."""
    native = arms["native"]
    target = sum(row.correct for row in native)
    budget = sum(row.usage.generated for row in native) // 3
    bounds = {}
    for label, columns in (("all", list(arms.values())), ("thinking", [native, arms["resumed"], arms["forced"]])):
        groups = [list(group) for group in zip(*columns, strict=True)]
        clean = [[row for row in group if clean_reply(row)] for group in groups]
        bounds[label] = breadth_report.selection_bound(groups, target, budget)
        bounds[label + "_clean"] = breadth_report.selection_bound(clean, target, budget)
    return bounds


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--tokenizer", type=click.Path(path_type=Path), default="scratch/tokenizer/tokenizer.json")
def report(directory: Path, tokenizer: Path):
    rows = json.loads(breadth.checked(directory / "panel.json", PANEL_SHA).read_bytes())
    prompts = json.loads(breadth.checked(directory / "prompt_ids.json", PROMPTS_SHA).read_bytes())
    tok = Tokenizer.from_file(str(breadth.checked(tokenizer, practice_report.TOKENIZER_SHA)))
    baseline = read_baseline(directory, rows, prompts, tok)
    native, direct = baseline[: len(rows)], baseline[len(rows) :]
    resumed, forced, changed, costs = read_pairs(directory, rows, prompts, native, tok)
    arms = dict(native=native, direct=direct, resumed=resumed, forced=forced)
    subjects = {s: [i for i, r in enumerate(rows) if r["subject"] == s] for s in breadth.MATH[1:]}
    subjects["all"] = list(range(len(rows)))
    totals = {}
    for subject, indices in subjects.items():
        totals[subject] = comparison(arms, indices)
        totals[subject + "-continued"] = comparison(arms, [i for i in indices if i in changed])
    losses = [i for i in sorted(changed) if resumed[i].correct and not forced[i].correct]
    totals["lost_vs_resumed"] = comparison(arms, losses)
    # Stratify by the observed forced reply only to locate costs and losses.
    for label, indices in (("continued", sorted(changed)), ("losses", losses)):
        clean = [
            i for i in indices if not (forced[i].usage.malformed or forced[i].usage.unclosed or forced[i].usage.cutoffs)
        ]
        totals[label + "-clean"] = comparison(arms, clean)
        totals[label + "-other"] = comparison(arms, sorted(set(indices) - set(clean)))
    click.echo(json.dumps(dict(suffix_tokens=costs, comparisons=totals, hindsight=hindsight(arms))))


if __name__ == "__main__":
    report()
