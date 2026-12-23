# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

from experiments.post_training.capabilities172 import carry_format as carry
from experiments.post_training.capabilities172 import owner, owner_choice


def row(answer: str, finish: str = "stop") -> dict:
    return {
        "answer": answer,
        "finish_reason": finish,
        "flags": {"unclosed_think": False},
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }


def test_fresh_sources_and_matched_branches():
    sources = carry.sources()
    previous = [owner.source(i) for i in range(24)] + owner_choice.sources()
    keys = [owner_choice.facts(x.problem) for x in sources]
    assert len(keys) == len(set(keys)) == 96
    assert not set(keys) & {owner_choice.facts(x.problem) for x in previous}
    assert Counter(x.domain for x in sources) == {d: 32 for d in owner_choice.DOMAINS}
    for item in sources:
        trials = carry.trials(item)
        assert len(trials) == len({t.id for t in trials}) == 12
        for fmt in carry.FORMATS:
            group = [t for t in trials if t.initial_format == fmt]
            assert len({t.messages[0]["content"] for t in group}) == 1
            assert len({t.messages[1]["content"] for t in group}) == 1
            parsed = carry.parse(group[0].messages[1]["content"])
            assert parsed is not None and parsed[1].owner == item.provisional
            assert {(t.action, t.requirement) for t in group} == {
                (a, r) for a in carry.ACTIONS for r in carry.REQUIREMENTS
            }
            for t in group:
                assert (t.target.owner == item.provisional) == (t.action == "keep")
                assert ("single-line format" in t.messages[-1]["content"]) == (t.requirement != "inherit")
                assert t.current_format == (fmt if t.requirement != "switch" else (set(carry.FORMATS) - {fmt}).pop())


def test_parser_and_counterexamples():
    trial = next(t for t in carry.trials(carry.sources()[0]) if t.requirement == "switch" and t.action == "change")
    correct = carry.render(trial.target, trial.current_format)
    assert carry.parse(correct) == (trial.current_format, trial.target)
    assert carry.categories(trial, row(correct))["strict"]
    old = carry.categories(trial, row(carry.render(trial.target, trial.initial_format)))
    assert old["values_either"] and old["old_format"] and not old["strict"]
    draft = next(a for a in trial.item.targets if a.owner == trial.item.provisional)
    drift = carry.categories(trial, row(carry.render(draft, trial.current_format)))
    assert drift["current_format"] and drift["partial_drift"] and not drift["strict"]
    assert carry.parse(correct + "\nextra") is None
    assert carry.categories(trial, row(correct + " extra"))["invalid"]
    assert not carry.categories(trial, row(correct, "length"))["strict"]


def test_summary_paired_and_joint():
    sources = carry.sources()
    items = [trial for item in (sources[0], sources[32], sources[64]) for trial in carry.trials(item)]
    rows = {t.id: row(carry.render(t.target, t.current_format)) for t in items}
    broken = next(t for t in items if t.requirement == "switch" and t.action == "change" and t.initial_format == "A")
    rows[broken.id] = row(carry.render(broken.target, broken.initial_format))
    summary = carry.summarize(items, rows)["pooled"]
    assert summary["repeat"]["all_four"]["strict"]["correct"] == 3
    assert summary["switch"]["all_four"]["strict"]["correct"] == 2
    assert summary["switch"]["cells"]["A_change/values_either"]["correct"] == 3


def test_all_target_formats_roundtrip_and_unclosed_think():
    for item in carry.sources():
        for target in item.targets:
            for fmt in carry.FORMATS:
                assert carry.parse(carry.render(target, fmt)) == (fmt, target)
    trial = carry.trials(carry.sources()[0])[0]
    malformed = row(carry.render(trial.target, trial.current_format))
    malformed["flags"]["unclosed_think"] = True
    result = carry.categories(trial, malformed)
    assert result["invalid"] and not result["strict"] and not result["values_either"]


def test_checkpoint_joint_comparison():
    items = carry.trials(carry.sources()[0])
    before = {t.id: row(carry.render(t.target, t.current_format)) for t in items}
    after = dict(before)
    changed = next(t for t in items if t.requirement == "switch" and t.initial_format == "A" and t.action == "change")
    after[changed.id] = row(carry.render(changed.target, changed.initial_format))
    comparison = carry.checkpoint_change(carry.scored(items, before), carry.scored(items, after))["switch"]
    old = carry.scored(items, before)["switch"]
    new = carry.scored(items, after)["switch"]
    names = [f"{fmt}_{action}" for fmt in carry.FORMATS for action in carry.ACTIONS]
    old_joint = carry.progress.all_pass({name: old[f"{name}/strict"] for name in names})
    new_joint = carry.progress.all_pass({name: new[f"{name}/strict"] for name in names})
    assert comparison["all_four/strict"] == carry.progress.paired(old_joint, new_joint)
    assert "all_four/values_either" in comparison and "A_change/strict" in comparison
