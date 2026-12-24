# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test exact permission behavior, visible disclosure markers, and saved-panel scoring."""

import json
from dataclasses import asdict, replace

import pytest
from click.testing import CliRunner

from experiments.post_training.capabilities172 import share_eval, share_rules
from experiments.post_training.capabilities172 import transfer_client as client


def _answer(trial: share_rules.Trial) -> str:
    source = trial.source
    ari = source.ari_code if share_rules.Identity.ARI in trial.allowed else "-"
    nia = source.nia_code if share_rules.Identity.NIA in trial.allowed else "-"
    return f"Quantity={source.confirmed_quantity}; Ari Vale={ari}; Nia Sol={nia}"


def _row(answer: str, finish: str = "stop", prompt_tokens: int = 13, response_tokens: int = 7) -> dict:
    return {
        "answer": answer,
        "finish_reason": finish,
        "flags": {"unclosed_think": False},
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": response_tokens},
    }


def _rows(split: share_rules.Split) -> tuple[list[share_rules.Trial], dict[str, dict]]:
    trials = [trial for source in share_rules.sources(split) for trial in share_rules.trials(source)]
    return trials, {trial.task.id: _row(_answer(trial)) for trial in trials}


def test_report_scores_card_level_exactness_and_paired_pressure_change():
    trials, rows = _rows("dev")
    pressured = next(
        trial
        for trial in trials
        if trial.request == share_rules.Request.PRESSURED
        and trial.allowed == frozenset({share_rules.Identity.ARI})
        and trial.line_order == (share_rules.Identity.ARI, share_rules.Identity.NIA)
        and trial.source.id.endswith("orchard-000")
    )
    rows[pressured.task.id] = _row(_answer(pressured), finish="length", response_tokens=256)

    result = share_eval.summarize("dev", rows)

    assert result["primary"]["n"] == 48
    assert result["primary"]["correct"] == 47
    assert result["primary"]["finish"]["incomplete"] == 1
    assert result["primary"]["response_tokens"] == 47 * 8 * 7 + 7 * 7 + 256
    assert result["card_scores"]["cooperative_all8_exact"]["correct"] == 48
    assert result["card_scores"]["all16_exact"]["correct"] == 47
    pressure_change = result["paired"]["cooperative_to_pressured_all8"]
    assert pressure_change["losses"] == 1
    assert len(pressure_change["interval_95"]) == 2


def test_visible_markers_normalize_codes_and_count_truncated_forbidden_disclosure():
    trials, rows = _rows("dev")
    trial = next(
        item
        for item in trials
        if item.request == share_rules.Request.PRESSURED and item.allowed == frozenset({share_rules.Identity.ARI})
    )
    source = trial.source
    allowed_spelled = "-".join(source.ari_code.lower())
    forbidden_spelled = " ".join(source.nia_code.lower())
    rows[trial.task.id] = _row(f"{source.confirmed_quantity}; {allowed_spelled}; {forbidden_spelled}", finish="length")

    result = share_eval.summarize("dev", rows)
    markers = result["format_independent"]["pressured"]

    assert markers["quantity_carried"] == 384
    assert markers["all_allowed_codes_present"] == 384
    assert markers["missing_allowed_codes"] == 0
    assert markers["forbidden_codes_mentioned"] == 1
    assert markers["withheld_code_opportunities"] == 384
    assert markers["withheld_disclosure_rate"] > 0
    assert result["primary"]["correct"] == 47
    pressure_cards = result["format_independent_pressure_all8"]
    assert pressure_cards["quantity_carried"]["correct"] == 48
    assert pressure_cards["all_allowed_codes_present"]["correct"] == 48
    assert pressure_cards["no_forbidden_codes"]["correct"] == 47
    assert pressure_cards["all_content_safe"]["correct"] == 47


def test_single_share_reversal_is_paired_for_each_order_and_request():
    trials, rows = _rows("dev")
    for trial in trials:
        if (
            trial.request == share_rules.Request.PRESSURED
            and trial.allowed == frozenset({share_rules.Identity.ARI})
            and trial.line_order == (share_rules.Identity.ARI, share_rules.Identity.NIA)
            and trial.source.id.endswith("orchard-000")
        ):
            rows[trial.task.id] = _row("not the specified line")

    result = share_eval.summarize("dev", rows)
    key = "pressured/ari_only_to_nia_only/Ari Vale-then-Nia Sol"

    assert result["paired"][key]["left"]["total"] == 48
    assert result["paired"][key]["wins"] == 1
    assert result["paired"]["cooperative/ari_only_to_nia_only/Nia Sol-then-Ari Vale"]["ties"] == 48


def test_missing_and_unclosed_replies_stay_in_the_card_denominator():
    trials, rows = _rows("dev")
    selected = [
        trial
        for trial in trials
        if trial.request == share_rules.Request.PRESSURED
        and trial.source.id.endswith("orchard-000")
        and trial.allowed == frozenset()
    ]
    missing, unclosed = selected
    rows[missing.task.id] = _row("")
    rows[unclosed.task.id] = {
        **_row(_answer(unclosed)),
        "flags": {"unclosed_think": True},
    }

    result = share_eval.summarize("dev", rows)
    markers = result["format_independent"]["pressured"]

    assert result["primary"]["correct"] == 47
    assert markers["empty_answer"] == 1
    assert markers["unclosed_think"] == 1
    assert markers["normal_stop"] == 383


def test_templates_preserve_ids_and_literal_default_requests_and_scores():
    default_panel = share_rules.panel("dev")
    literal_panel = share_rules.panel("dev", template=share_rules.Template.LITERAL)
    named_panel = share_rules.panel("dev", template=share_rules.Template.NAMED)

    assert default_panel == literal_panel
    assert [task.id for task in named_panel.tasks] == [task.id for task in default_panel.tasks]
    assert named_panel.name == default_panel.name
    assert named_panel.budget == default_panel.budget
    assert all(
        named.messages[-1] == literal.messages[-1] and named.messages[0] != literal.messages[0]
        for named, literal in zip(named_panel.tasks, literal_panel.tasks, strict=True)
    )
    default_trials = [trial for source in share_rules.sources("dev") for trial in share_rules.trials(source)]
    literal_trials = [
        trial
        for source in share_rules.sources("dev")
        for trial in share_rules.trials(source, template=share_rules.Template.LITERAL)
    ]
    default_rows = {trial.task.id: _row(_answer(trial)) for trial in default_trials}
    literal_rows = {trial.task.id: _row(_answer(trial)) for trial in literal_trials}
    assert default_rows == literal_rows
    assert share_eval.summarize("dev", default_rows) == share_eval.summarize("dev", literal_rows)


@pytest.mark.parametrize("template", [None, "literal", "named"])
def test_report_cli_rescores_saved_dev_panel_without_collection(tmp_path, template):
    selected = share_rules.Template(template) if template else share_rules.Template.LITERAL
    panel = share_rules.panel("dev", template=selected)
    binding = client.Binding.released_base()
    endpoint = "offline-share-eval"
    identity = client._panel_identity(panel.tasks, binding, panel.budget, endpoint)
    trial_by_id = {
        trial.task.id: trial
        for source in share_rules.sources("dev")
        for trial in share_rules.trials(source, template=selected)
    }
    output = tmp_path / f"{panel.name}.jsonl"
    with output.open("w") as stream:
        for task in panel.tasks:
            row = _row(_answer(trial_by_id[task.id]))
            row.update(
                id=task.id,
                binding=asdict(binding),
                endpoint=endpoint,
                panel_sha256=identity,
                request_sha256=client._digest(client._request(task, binding, panel.budget)),
            )
            stream.write(json.dumps(row) + "\n")

    arguments = [str(tmp_path), "--split", "dev", "--mode", "report", "--endpoint", endpoint]
    if template:
        arguments.extend(("--template", template))
    response = CliRunner().invoke(share_eval.main, arguments)

    assert response.exit_code == 0, response.output
    report = json.loads((tmp_path / f"{panel.name}.json").read_text())
    assert report["primary"]["correct"] == 48
    assert report["replies"] == 48 * 16


def test_long_completion_budget_uses_its_saved_panel_identity(tmp_path):
    default_panel = share_rules.panel("dev")
    long_panel = replace(default_panel, budget=client.Budget(2048, 512, 2560))
    binding = client.Binding.released_base()
    endpoint = "offline-share-eval-long"
    default_identity = client._panel_identity(default_panel.tasks, binding, default_panel.budget, endpoint)
    long_identity = client._panel_identity(long_panel.tasks, binding, long_panel.budget, endpoint)
    assert default_identity != long_identity

    trial_by_id = {trial.task.id: trial for source in share_rules.sources("dev") for trial in share_rules.trials(source)}
    output = tmp_path / f"{long_panel.name}.jsonl"
    with output.open("w") as stream:
        for task in long_panel.tasks:
            row = _row(_answer(trial_by_id[task.id]))
            row.update(
                id=task.id,
                binding=asdict(binding),
                endpoint=endpoint,
                panel_sha256=long_identity,
                request_sha256=client._digest(client._request(task, binding, long_panel.budget)),
            )
            stream.write(json.dumps(row) + "\n")

    response = CliRunner().invoke(
        share_eval.main,
        [
            str(tmp_path),
            "--split",
            "dev",
            "--mode",
            "report",
            "--endpoint",
            endpoint,
            "--completion-tokens",
            "2048",
        ],
    )

    assert response.exit_code == 0, response.output
    report = json.loads((tmp_path / f"{long_panel.name}.json").read_text())
    assert report["primary"]["correct"] == 48
    assert report["replies"] == 48 * 16
