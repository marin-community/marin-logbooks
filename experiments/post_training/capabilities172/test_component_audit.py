# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import budget_action, component_audit


def test_component_audit_keeps_numbers_and_sets_separate():
    task = next(t for t in budget_action.trials() if t.variant == "keep_commit")
    budget, letters = task.target.split()
    revised, alternative = task.foil.split()
    spaced = " ".join(reversed(letters))
    assert component_audit.component_choices(task, f"{revised} {spaced}", "stop") == ("alternative", "target")
    assert component_audit.component_choices(task, f"{budget} {alternative}", "stop") == ("target", "alternative")
    assert component_audit.component_choices(task, f"{budget} {letters}!", "stop") == ("target", "other")
    assert component_audit.component_choices(task, f"{budget} {letters}{letters[0]}", "stop") == ("target", "other")
    assert component_audit.component_choices(task, task.target, "length") == ("unfinished", "unfinished")
