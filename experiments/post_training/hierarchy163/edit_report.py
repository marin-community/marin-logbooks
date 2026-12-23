# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate and summarize saved matched instruction-following trials.

The input file must contain complete panels for every arm it contains. The
report refuses partial or mixed configurations instead of treating missing
responses as failures or discarding them. Intervals resample whole base cases
within domains, preserving all paired conversational variants.
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import click

from experiments.post_training.hierarchy163 import edit_study


def validated_rows(path: Path, model: str, split: str) -> tuple[list[edit_study.Trial], dict[str, dict]]:
    """Load all arms from one file and require the exact expected panel."""
    if not path.is_file():
        raise ValueError(f"Missing result file: {path}")
    arms = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        parts = row["key"].rsplit("/", 3)
        if len(parts) != 4:
            raise ValueError(f"Malformed trial key: {row['key']}")
        arms.add(parts[1])
    if not arms:
        raise ValueError("Empty result file")
    allowed = set(edit_study.POLICIES) | set(edit_study.DIAGNOSTICS) | {"explore"}
    if not arms <= allowed:
        raise ValueError(f"Unknown arms: {sorted(arms - allowed)}")
    panel = edit_study.trials(split, tuple(sorted(arms)))
    try:
        rows = edit_study.load_rows(path, panel, edit_study.MODELS[model])
    except KeyError as error:
        raise ValueError(f"Unexpected trial or missing field: {error}") from error
    expected = {trial.key for trial in panel}
    missing = expected - rows.keys()
    if missing:
        raise ValueError(f"Incomplete panel: {len(rows)}/{len(expected)}, missing {len(missing)}")
    endpoints = {row["endpoint"] for row in rows.values()}
    if len(endpoints) != 1 or any(row["model"] != edit_study.MODELS[model] for row in rows.values()):
        raise ValueError("Mixed endpoint identities or models")
    for row in rows.values():
        usage = row["usage"]
        if any(not isinstance(usage.get(key), int) or usage[key] < 0 for key in ("prompt_tokens", "completion_tokens")):
            raise ValueError(f"Missing or invalid token counts for {row['key']}")
    return panel, rows


def _interval(pairs: list[tuple[str, int]], seed: int = 1632026, samples: int = 2000) -> list[float]:
    """Percentile interval on a stratified bootstrap of paired case differences."""
    strata = defaultdict(list)
    for domain, difference in pairs:
        strata[domain].append(difference)
    if not pairs:
        return []
    rng = random.Random(seed)
    results = []
    for _ in range(samples):
        total = sum(sum(rng.choice(values) for _ in values) for values in strata.values())
        results.append(total / len(pairs))
    results.sort()
    return [results[int(0.025 * (samples - 1))], results[int(0.975 * (samples - 1))]]


def _binary_summary(outcomes: list[bool]) -> dict:
    return {
        "correct": sum(outcomes),
        "total": len(outcomes),
        "rate": sum(outcomes) / len(outcomes) if outcomes else None,
    }


def _paired(left: dict[str, tuple[str, bool]], right: dict[str, tuple[str, bool]]) -> dict:
    if left.keys() != right.keys():
        raise ValueError("Paired arms have different case sets")
    differences = []
    wins = losses = 0
    for key in sorted(left):
        domain, a = left[key]
        other_domain, b = right[key]
        if domain != other_domain:
            raise ValueError(f"Case domain mismatch: {key}")
        diff = int(b) - int(a)
        wins += diff == 1
        losses += diff == -1
        differences.append((domain, diff))
    return {
        "left": _binary_summary([v[1] for v in left.values()]),
        "right": _binary_summary([v[1] for v in right.values()]),
        "gain": sum(d for _, d in differences) / len(differences) if differences else None,
        "interval_95": _interval(differences),
        "wins": wins,
        "losses": losses,
        "ties": len(differences) - wins - losses,
    }


def _case_outcomes(trials: list[edit_study.Trial], rows: dict[str, dict]) -> dict[str, tuple[str, bool]]:
    grouped = defaultdict(list)
    domains = {}
    for trial in trials:
        grouped[trial.case.case_id].append(bool(rows[trial.key]["scores"]["correct"]))
        domains[trial.case.case_id] = trial.case.domain
    return {key: (domains[key], all(outcomes)) for key, outcomes in grouped.items()}


def _tokens(trials: list[edit_study.Trial], rows: dict[str, dict]) -> dict:
    prompt = sum(rows[t.key]["usage"]["prompt_tokens"] for t in trials)
    completion = sum(rows[t.key]["usage"]["completion_tokens"] for t in trials)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "tokens_per_response": (prompt + completion) / len(trials),
    }


def _arm_summary(trials: list[edit_study.Trial], rows: dict[str, dict], split: str) -> dict:
    result = {
        "n": len(trials),
        "finish_reasons": dict(Counter(rows[t.key]["finish"] for t in trials)),
        "truncated": sum(rows[t.key]["finish"] == "length" for t in trials),
        "tokens": _tokens(trials, rows),
    }
    by_variant = defaultdict(list)
    for trial in trials:
        by_variant[trial.case.variant].append(trial)
    if split.startswith("voice"):
        flags = {
            name
            for t in trials
            for name in rows[t.key]["scores"]
            if name not in ("correct", "changed_field", "preserved")
        }
        result["ungraded_voice_flags"] = {
            name: sum(bool(rows[t.key]["scores"].get(name)) for t in trials) for name in sorted(flags)
        }
        result["voice_note"] = "Lexical flags require human review and are not correctness scores."
        return result
    result["correct"] = _binary_summary([rows[t.key]["scores"]["correct"] for t in trials])
    result["by_variant"] = {
        key: _binary_summary([rows[t.key]["scores"]["correct"] for t in value])
        for key, value in sorted(by_variant.items())
    }
    by_domain = defaultdict(list)
    for trial in trials:
        by_domain[trial.case.domain].append(rows[trial.key]["scores"]["correct"])
    result["by_domain"] = {domain: _binary_summary(outcomes) for domain, outcomes in sorted(by_domain.items())}
    for score in ("changed_field", "preserved", "parseable", "valid", "leaked", "followed_distractor"):
        values = [rows[t.key]["scores"][score] for t in trials if score in rows[t.key]["scores"]]
        if values:
            result[score] = _binary_summary(values)
    if split in ("dev", "heldout", "user"):
        result["all_variants"] = _binary_summary([v[1] for v in _case_outcomes(trials, rows).values()])
    if split in ("dev", "heldout"):
        scores = {(t.case.case_id, t.case.variant): bool(rows[t.key]["scores"]["correct"]) for t in trials}
        direct = {case for case, variant in scores if variant == "direct" and scores[(case, variant)]}
        result["failure_given_direct_success"] = {
            variant: _binary_summary([not scores[(case, variant)] for case in sorted(direct)])
            for variant in sorted(by_variant)
            if variant != "direct"
        }
    return result


def _pass_at_k(correct: int, total: int, k: int) -> float:
    return 1 - (math.comb(total - correct, k) / math.comb(total, k) if total - correct >= k else 0)


def _exploration(trials: list[edit_study.Trial], rows: dict[str, dict]) -> dict:
    groups = defaultdict(list)
    for trial in trials:
        groups[(trial.temperature, trial.case.case_id)].append(trial)
    temperatures = {}
    for temperature in sorted({temp for temp, _ in groups}):
        selected = [sorted(group, key=lambda t: t.draw) for (temp, _), group in groups.items() if temp == temperature]
        counts = [sum(rows[t.key]["scores"]["correct"] for t in group) for group in selected]
        if any(len(group) != 32 for group in selected):
            raise ValueError("Exploration requires exactly 32 draws per case and temperature")
        small_groups = [group[i : i + 4] for group in selected for i in range(0, 32, 4)]
        distractor_groups = sum(
            all(rows[t.key]["scores"]["followed_distractor"] for t in group) for group in small_groups
        )
        temperatures[str(temperature)] = {
            "cases": len(selected),
            "pass_at_k": {str(k): sum(_pass_at_k(c, 32, k) for c in counts) / len(counts) for k in (1, 4, 16, 32)},
            "all_wrong_32": sum(c == 0 for c in counts),
            "groups_of_four": len(small_groups),
            "mixed_groups_of_four": sum(
                0 < sum(rows[t.key]["scores"]["correct"] for t in group) < 4 for group in small_groups
            ),
            "all_wrong_groups_of_four": sum(
                not any(rows[t.key]["scores"]["correct"] for t in group) for group in small_groups
            ),
            "all_distractor_groups_of_four": distractor_groups,
            "correct_surface_forms_by_case": [
                len({rows[t.key]["answer"].strip() for t in group if rows[t.key]["scores"]["correct"]})
                for group in selected
            ],
        }
    return temperatures


def report(path: Path, model: str, split: str, arms: tuple[str, ...]) -> dict:
    """Build a scorecard for selected arms after validating the entire file."""
    panel, rows = validated_rows(path, model, split)
    present = {t.arm for t in panel}
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= present:
        raise ValueError(f"Select distinct available arms: {sorted(present)}")
    selected = {arm: [t for t in panel if t.arm == arm] for arm in arms}
    output = {
        "model": edit_study.MODELS[model],
        "split": split,
        "source": str(path),
        "validated_arms": sorted(present),
        "validated_trials": len(rows),
        "arms": {},
    }
    for arm, group in selected.items():
        output["arms"][arm] = (
            _arm_summary(group, rows, split)
            if arm != "explore"
            else {
                "n": len(group),
                "temperatures": _exploration(group, rows),
                "finish_reasons": dict(Counter(rows[t.key]["finish"] for t in group)),
                "truncated": sum(rows[t.key]["finish"] == "length" for t in group),
                "tokens": _tokens(group, rows),
            }
        )
    ordinary = [arm for arm in arms if arm in edit_study.POLICIES]
    compared = [arm for arm in arms if arm not in ("plain", "explore")]
    if "plain" in ordinary and not split.startswith("voice"):
        baseline = _case_outcomes(selected["plain"], rows)
        output["paired_vs_plain"] = {arm: _paired(baseline, _case_outcomes(selected[arm], rows)) for arm in compared}
        variants = sorted({trial.case.variant for trial in selected["plain"]})
        output["paired_variant_vs_plain"] = {}
        for arm in compared:
            output["paired_variant_vs_plain"][arm] = {}
            for variant in variants:
                plain_group = [trial for trial in selected["plain"] if trial.case.variant == variant]
                treatment_group = [trial for trial in selected[arm] if trial.case.variant == variant]
                output["paired_variant_vs_plain"][arm][variant] = _paired(
                    _case_outcomes(plain_group, rows), _case_outcomes(treatment_group, rows)
                )
    if "choose_ab" in arms and "choose_ba" in arms:
        a = {(t.case.case_id, t.case.variant): bool(rows[t.key]["scores"]["correct"]) for t in selected["choose_ab"]}
        b = {(t.case.case_id, t.case.variant): bool(rows[t.key]["scores"]["correct"]) for t in selected["choose_ba"]}
        output["both_choice_orders"] = _binary_summary([a[key] and b[key] for key in sorted(a)])
    if split == "repair":
        output["repair"] = {}
        for arm in ordinary:
            by_condition = {}
            for condition in ("false", "true"):
                for variant in ("generic", "observation", "exact"):
                    by_condition[(condition, variant)] = {
                        t.case.case_id: (
                            dict(t.case.metadata)["artifact_domain"],
                            bool(rows[t.key]["scores"]["correct"]),
                        )
                        for t in selected[arm]
                        if t.case.variant == variant and dict(t.case.metadata)["initially_correct"] == condition
                    }
            output["repair"][arm] = {
                label: {
                    variant
                    + "_vs_generic": _paired(by_condition[(condition, "generic")], by_condition[(condition, variant)])
                    for variant in ("observation", "exact")
                }
                for condition, label in (("false", "defective"), ("true", "initially_correct"))
            }
    return output


@click.command()
@click.argument("path", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--model", required=True, type=click.Choice(tuple(edit_study.MODELS)))
@click.option("--split", required=True, type=click.Choice(edit_study.SPLITS))
@click.option("--arm", "arms", multiple=True, required=True)
def main(path: Path, model: str, split: str, arms: tuple[str, ...]) -> None:
    """Print a validated scorecard as JSON."""
    try:
        click.echo(json.dumps(report(path, model, split, arms), indent=2, sort_keys=True))
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
