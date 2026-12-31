# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from taskcompendium.models import VerifyitGrader, verifyit_spec
from verifyit.modes.grade_exact import grade_exact_candidate
from verifyit.spec import ExactSpec

from experiments.post_training.instructions233 import rehearsal


def test_protection_changes_only_one_color_and_the_other_edit_still_counts():
    # Start with a brown ribbon, black stamp and purple border. Request gray ribbon and gold border.
    for allowed, expected, wrong in [
        (False, "gold-brown-black", "gold-gray-black"),
        (True, "gold-gray-black", "gold-brown-black"),
    ]:
        item = rehearsal.task(rehearsal.binding(23336, 1, allowed))
        assert isinstance(item.grader, VerifyitGrader)
        spec = verifyit_spec(item.grader)
        assert isinstance(spec, ExactSpec)
        assert grade_exact_candidate(spec, expected).reward == 1
        assert grade_exact_candidate(spec, wrong).reward == 0
        assert grade_exact_candidate(spec, expected.replace("gold", "purple")).reward == 0
