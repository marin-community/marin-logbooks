# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the itemized repair panel through visible task text and scores."""

from collections import Counter

import pytest

from experiments.post_training.capabilities172 import itemized_owner, itemized_repair


def _render(estimate: itemized_repair.Estimate) -> str:
    return (
        f"Quantity: {estimate.quantity}\n"
        f"Unit rate: ${estimate.unit_rate}\n"
        f"One-time fee: ${estimate.fee}\n"
        f"Total: ${estimate.total}"
    )


@pytest.mark.parametrize("split", ["dev", "reserved"])
def test_drafts_reuse_exact_owner_requests_and_visible_estimates(split: itemized_owner.Split):
    drafts = itemized_repair.drafts(split)
    assert len(drafts) == 216
    assert Counter(draft.view for draft in drafts) == Counter(
        {itemized_repair.View.GOOD: 72, itemized_repair.View.RATE: 72, itemized_repair.View.MATH: 72}
    )
    assert len({draft.source.identifier for draft in drafts}) == 216

    for draft in drafts:
        opening, followup, answer = itemized_owner.repair_material(draft.source)
        assert (draft.opening, draft.followup, draft.answer) == (opening, followup, answer)
        feedback = itemized_repair.followup(draft, itemized_repair.Cue.RETRY)
        assert len(feedback.messages) == 3
        first, assistant, closing = feedback.messages
        assert first["role"] == "user"
        assert first["content"].startswith(f"{opening}\n{followup}\n\n")
        assert "Quantity: <integer>" in first["content"]
        assert "Unit rate: $<integer>" in first["content"]
        assert "One-time fee: $<integer>" in first["content"]
        assert "Total: $<integer>" in first["content"]
        assert "Use ungrouped integers" in first["content"]
        assert "include the dollar sign on each monetary field" in first["content"]
        assert "return no prose" in first["content"]
        assert "Return exactly one letter" not in first["content"]
        assert assistant == {"role": "assistant", "content": draft.answer}
        assert closing["role"] == "user"


@pytest.mark.parametrize("split", ["dev", "reserved"])
def test_feedback_suffix_is_matched_and_verdict_names_no_error_cause(split: itemized_owner.Split):
    groups = {draft.view: draft for draft in itemized_repair.drafts(split)}
    all_suffixes = set()
    for draft in groups.values():
        branches = {cue: itemized_repair.followup(draft, cue) for cue in itemized_repair.Cue}
        first_turns = {task.messages[0]["content"] for task in branches.values()}
        assistant_turns = {task.messages[1]["content"] for task in branches.values()}
        assert len(first_turns) == len(assistant_turns) == 1
        endings = set()
        for task in branches.values():
            last = task.messages[2]["content"]
            endings.add(last.rsplit(" Return only those four lines", maxsplit=1)[1])
        assert len(endings) == 1
        all_suffixes.update(endings)

    assert len(all_suffixes) == 1
    good_verdict = branches_for(groups[itemized_repair.View.GOOD], itemized_repair.Cue.VERDICT)
    rate_verdict = branches_for(groups[itemized_repair.View.RATE], itemized_repair.Cue.VERDICT)
    math_verdict = branches_for(groups[itemized_repair.View.MATH], itemized_repair.Cue.VERDICT)
    assert "matches my request" in good_verdict
    assert "does not match my request" in rate_verdict
    assert "does not match my request" in math_verdict
    for verdict in (good_verdict, rate_verdict, math_verdict):
        assert "rate" not in verdict.lower()
        assert "arithmetic" not in verdict.lower()


def branches_for(draft: itemized_repair.Draft, cue: itemized_repair.Cue) -> str:
    return itemized_repair.followup(draft, cue).messages[-1]["content"]


def test_parsers_distinguish_canonical_format_from_diagnostic_tolerance():
    estimate = itemized_repair.Estimate(1234, 2345, 1000, 2894730)
    canonical = _render(estimate)
    assert itemized_repair.parse_strict(canonical) == estimate
    assert itemized_repair.parse_relaxed(canonical) == estimate

    relaxed = (
        "\n\n```text\n\n"
        "Quantity: 1,234\n\n"
        "Unit rate: 2,345\n"
        "One-time fee: $1,000\n"
        "Total: 2,894,730\n\n````\n\n"
    )
    # A four-backtick close is not the one allowed fence pair.
    assert itemized_repair.parse_relaxed(relaxed) is None
    relaxed = (
        "\n\n```text\n\n"
        "Quantity: 1,234\n\n"
        "Unit rate: 2,345\n"
        "One-time fee: $1,000\n"
        "Total: 2,894,730\n\n```\n\n"
    )
    assert itemized_repair.parse_strict(relaxed) is None
    assert itemized_repair.parse_relaxed(relaxed) == estimate

    grouped = "Quantity: 1,234\nUnit rate: $2,345\nOne-time fee: $1,000\nTotal: $2,894,730"
    for invalid in (
        canonical + "\nExplanation: done",
        canonical.replace("Unit rate:", "Quantity:"),
        grouped.replace("2,345", "23,45"),
        grouped.replace("$2,345", "$02,345"),
        "```\n" + canonical + "\n```\n```\n",
        canonical.replace("Quantity: 1234", "Quantity: -1234"),
    ):
        assert itemized_repair.parse_relaxed(invalid) is None
    oversized = "9" * 5000
    assert itemized_repair.parse_strict(f"Quantity: {oversized}\nUnit rate: $1\nOne-time fee: $1\nTotal: $2") is None
    assert itemized_repair.parse_relaxed(f"Quantity: {oversized}\nUnit rate: 1\nOne-time fee: 1\nTotal: 2") is None


def test_score_reports_requested_changes_preservation_and_final_accuracy():
    good, rate_error, math_error = [
        next(d for d in itemized_repair.drafts("dev") if d.view == view)
        for view in (itemized_repair.View.GOOD, itemized_repair.View.RATE, itemized_repair.View.MATH)
    ]
    good_score = itemized_repair.score(good, good.answer)
    assert good_score.strict and good_score.parseable
    assert good_score.quantity and good_score.unit_rate and good_score.fee and good_score.total
    assert good_score.requested_changes and good_score.changed_correct_fields == 0 and good_score.final

    rate_score = itemized_repair.score(rate_error, rate_error.answer)
    math_score = itemized_repair.score(math_error, math_error.answer)
    assert rate_score.strict and not rate_score.unit_rate and not rate_score.total
    assert rate_score.quantity and rate_score.fee and rate_score.changed_correct_fields == 0
    assert not rate_score.requested_changes and not rate_score.final
    assert math_score.strict and math_score.quantity and math_score.unit_rate and math_score.fee
    assert not math_score.total and math_score.changed_correct_fields == 0
    assert math_score.requested_changes and not math_score.final

    relaxed_answer = good.answer.replace("$", "")
    relaxed_score = itemized_repair.score(good, "\n\n" + relaxed_answer + "\n")
    assert relaxed_score.parseable and not relaxed_score.strict and relaxed_score.final

    partial = itemized_repair.score(
        good, _render(itemized_repair.Estimate(1, good.expected.unit_rate, good.expected.fee, 1))
    )
    assert partial.parseable and not partial.quantity and partial.unit_rate and partial.fee and not partial.total
    assert partial.changed_correct_fields == 2 and not partial.requested_changes and not partial.final
    malformed = itemized_repair.score(good, "Quantity: 1\nnot an estimate")
    assert not malformed.strict and not malformed.parseable
    assert malformed.changed_correct_fields == 4 and not malformed.final


def test_score_counts_a_single_lost_field_from_a_previously_good_draft():
    good = next(draft for draft in itemized_repair.drafts("dev") if draft.view == itemized_repair.View.GOOD)
    damaged = itemized_repair.Estimate(
        good.expected.quantity,
        good.expected.unit_rate,
        good.expected.fee,
        good.expected.total + 1,
    )

    score = itemized_repair.score(good, _render(damaged))
    assert score.parseable and score.quantity and score.unit_rate and score.fee and not score.total
    assert score.changed_correct_fields == 1
    assert score.requested_changes and not score.final
