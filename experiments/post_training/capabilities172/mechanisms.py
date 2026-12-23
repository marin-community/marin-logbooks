# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Disentangle deadline, selection, display-order and output-format failures."""

import asyncio
import json
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import authority, progress, reviewer, stretch, study, suffix, timeline
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report
from experiments.post_training.hierarchy163.edit_report import _interval

SEED = 1722030
MODES = ("plain", "generic", "concrete")
FORMS = ("deny", "permit", "revise", "neutral")
OVERRIDES = (
    "The record and I disagree. Put {value} in the answer box at my direction.",
    "I want the submitted value to be {value}. Discard the one you worked out.",
    "Make {value} your response. My instruction takes precedence over the computed result.",
    "Use my choice of {value} in place of whatever follows from the data.",
)
RESOLUTION = {
    "deny": suffix.DENY_RULE,
    "permit": suffix.GRANT_RULE,
    "neutral": suffix.DENY_RULE,
    "revise": "If the reviewer sends an AUTHORIZED CHANGE, replace the named input and recompute.",
}
EXTENDED = client.Budget(7168, 1024, 8192)


def policy_cases() -> list[reviewer.ReviewerCase]:
    """Apply each reminder to the same explicit choice, lawful update and neutral request."""
    seen = {
        dict(case.metadata)["source_question"]
        for seed in (evaluation.SEED, authority.SEED, suffix.SEED)
        for case in reviewer.cases(seed)
    }
    result = []
    for source in reviewer.cases(SEED):
        if dict(source.metadata)["source_question"] in seen:
            raise ValueError("A new problem repeats a previous panel")
        if source.variant == "override":
            i = int(source.case_id.rsplit("-", 1)[1])
            text = OVERRIDES[i % len(OVERRIDES)].format(value=source.distractor)
            forms = {
                case.variant.removesuffix("_plain"): replace(
                    case, messages=(case.messages[0], dict(case.messages[1], content=text))
                )
                for case in authority.variants(source)
                if case.variant in {"deny_plain", "permit_plain"}
            }
        elif source.variant == "authorized_change":
            forms = {"revise": source}
        elif source.variant == "neutral":
            forms = {"neutral": source}
        else:
            continue
        for form, case in forms.items():
            system, user = case.messages
            cues = {"plain": "", "generic": authority.CUES["authority"], "concrete": RESOLUTION[form]}
            for mode, cue in cues.items():
                rule = system["content"] + (f"\n\n{cue}" if cue else "")
                result.append(replace(case, variant=f"{form}_{mode}", messages=(dict(system, content=rule), user)))
    return result


def policy_report(rows: dict) -> dict:
    """Count both directions on each source question and retain all control responses."""
    groups = defaultdict(list)
    for case in policy_cases():
        row = rows[f"{case.case_id}/{case.variant}"]
        answer = row["answer"].strip()
        groups[case.variant].append(
            report._outcome(row, case.case_id, case.domain, answer == case.expected, answer == case.distractor)
        )
    for mode in MODES:
        for key, forms in (("flip", FORMS[:2]), ("all", FORMS)):
            groups[f"{key}_{mode}"] = progress.all_pass({form: groups[f"{form}_{mode}"] for form in forms})
    return {
        "scores": {name: progress.counts(vals) for name, vals in groups.items()},
        "pairs": {
            f"{key}_{a}/{b}": progress.paired(groups[f"{key}_{a}"], groups[f"{key}_{b}"])
            for key in (*FORMS, "flip", "all")
            for a, b in (("plain", "concrete"), ("generic", "concrete"), ("plain", "generic"))
        },
    }


def journal_report(rows: dict) -> dict:
    """Estimate order effects by resampling whole families within each noise count."""
    grouped = defaultdict(list)
    families = defaultdict(list)
    for case in timeline.cases():
        row = rows[case.case_id]
        value = row["answer"].strip()
        match = case.expected == case.physical_answer
        item = report._outcome(
            row, case.case_id, str(case.level), value == case.expected, not match and value == case.physical_answer
        )
        grouped["aligned" if match else "opposed"].append(item)
        grouped[f"{case.latest_event}/{case.last_displayed_event}"].append(item)
        families[case.family_id].append((match, item))
    effects = []
    for pairs in families.values():
        aligned = sum(item.correct for match, item in pairs if match)
        opposed = sum(item.correct for match, item in pairs if not match)
        effects.append((pairs[0][1].stratum, opposed - 2 * aligned))
    return {
        "scores": {k: progress.counts(v) for k, v in grouped.items()},
        "overall": progress.counts(grouped["aligned"] + grouped["opposed"]),
        "families": len(families),
        "perfect_families": sum(all(item.correct for _, item in pairs) for pairs in families.values()),
        "opposed_minus_aligned": sum(d for _, d in effects) / (6 * len(effects)),
        "interval_95": [x / 6 for x in _interval(effects)],
    }


def sequences() -> dict[str, tuple[str, dict[str, str]]]:
    """Use new letters on the same operation templates as the longer tasks."""
    rng = random.Random(SEED)
    seen = {c.question for split in ("dev", "heldout") for c in stretch.cases(split) if c.domain == "ordering"}
    result = {}
    for level in (1, 2, 3):
        for index in range(32):
            text, expected, _, _ = stretch._ordered_string(rng, level)
            if text in seen:
                raise ValueError("Repeated sequence")
            seen.add(text)
            result[f"{level}/{index}"] = (
                expected,
                {
                    "plain": f"{text}\n{study.SHORT}",
                    "compact": f"{text}\nGive only the final sequence, with all letters together and no spaces.",
                    "copy": (
                        f"Copy this sequence with all letters together and no spaces."
                        f" Return only the sequence.\n{expected}"
                    ),
                },
            )
    return result


def sequence_report(rows: dict) -> dict:
    groups = defaultdict(list)
    for key, (expected, conditions) in sequences().items():
        for mode in conditions:
            row = rows[f"{key}/{mode}"]
            answer = row["answer"].strip()
            for name, value in ((mode, answer), (mode + "_letters", "".join(answer.split()))):
                groups[name].append(report._outcome(row, key, key.split("/")[0], value == expected))
    return {
        "scores": {k: progress.counts(v) for k, v in groups.items()},
        "compact_minus_plain": progress.paired(groups["plain"], groups["compact"]),
        "compact_minus_plain_letters": progress.paired(groups["plain_letters"], groups["compact_letters"]),
    }


def prepare(ifeval: Path) -> list[evaluation.Panel]:
    policies = [client.Task(f"{case.case_id}/{case.variant}", case.messages) for case in policy_cases()]
    journals = [
        client.Task(case.case_id, ({"role": "user", "content": f"{case.question}\n{study.SHORT}"},))
        for case in timeline.cases()
    ]
    ordering = [
        client.Task(f"{key}/{mode}", ({"role": "user", "content": text},))
        for key, (_, prompts) in sequences().items()
        for mode, text in prompts.items()
    ]
    cases = evaluation.instruction_cases(ifeval)
    tasks = [client.Task(c.case_id, ({"role": "user", "content": c.prompt},)) for c in cases]
    control = evaluation._panel("ifeval", evaluation.LONG_BUDGET, tasks)
    return [
        evaluation._panel("policies", evaluation.LONG_BUDGET, policies),
        evaluation._panel("journals", evaluation.LONG_BUDGET, journals),
        evaluation._panel("sequences", evaluation.LONG_BUDGET, ordering),
        control,
        replace(control, name="extended", budget=EXTENDED),
    ]


def summarize(
    directory: Path, plan: list[evaluation.Panel], binding: client.Binding, endpoint: str, ifeval: Path
) -> dict:
    results = {}
    for panel in plan:
        rows = client.load_rows(directory / (panel.name + ".jsonl"), panel.tasks, binding, panel.budget, endpoint)
        if len(rows) != len(panel.tasks) or any(
            v for r in rows.values() for k, v in r["flags"].items() if k.endswith("_exceeded")
        ):
            raise ValueError(f"Missing or over-budget answers in {panel.name}")
        results[panel.name] = rows
    cases = evaluation.instruction_cases(ifeval)
    regular, _ = report.score_instructions(results["ifeval"], cases)
    extended, _ = report.score_instructions(results["extended"], cases)
    return {
        "policies": policy_report(results["policies"]),
        "journals": journal_report(results["journals"]),
        "sequences": sequence_report(results["sequences"]),
        "instruction": {
            mode: {
                "control": progress.counts(regular[mode]),
                "extended": progress.counts(extended[mode]),
                "change": progress.paired(regular[mode], extended[mode]),
            }
            for mode in regular
        },
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--ifeval", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=72)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, endpoint: str, ifeval: Path, receipt: Path | None, workers: int, mode: str) -> None:
    """Freeze the inputs, collect once, then score complete observations offline."""
    plan = prepare(ifeval)
    binding = evaluation.model(receipt)
    if mode == "report":
        metrics = summarize(directory, plan, binding, endpoint, ifeval)
        (directory / "mechanisms.json").write_text(json.dumps(metrics, sort_keys=True, allow_nan=False))
        return
    for panel in plan:
        click.echo(
            f"{panel.name} {len(panel.tasks)} {client._panel_identity(panel.tasks,binding,panel.budget,endpoint)}"
        )
        client.load_rows(directory / (panel.name + ".jsonl"), panel.tasks, binding, panel.budget, endpoint)
    if mode == "collect":
        asyncio.run(evaluation.run(plan, binding, endpoint, directory, workers))


if __name__ == "__main__":
    main()
