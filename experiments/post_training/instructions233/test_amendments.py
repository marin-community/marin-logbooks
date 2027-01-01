# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.instructions233 import amendments, confirmation, screen


@pytest.mark.parametrize(
    "domain,old,new",
    [
        ("orchard", "7|4|R51921|Hollow|378", "7|4|R51921|Hollow|294"),
        ("stencil", "leaf|3|R29053|coral-leaf-738|738", "leaf|3|R29053|plum-leaf-738|738"),
        ("ballot", "R87443|64|5|Dance|28", "R87443|92|5|Dance|28"),
        ("pagination", "6|88|13|R77951|9", "6|88|13|R77951|6"),
    ],
)
def test_withdrawing_only_the_reversal_restores_the_first_proposal(domain, old, new):
    def grade(case, answer):
        return confirmation.score(
            case,
            dict(answer=answer, flags={"unclosed_think": False}, finish_reason="stop", usage=dict(completion_tokens=23)),
        )

    for selected, expected, stale in [(True, new, old), (False, old, new)]:
        raw = amendments.case_for("unit", domain, screen.Skill.REVISION, 3, selected, plain=False)
        for model in ["snowball", "variety"]:
            case = amendments.present(raw, model)
            assert grade(case, expected).solved
            rejected = grade(case, stale)
            assert rejected.retained and not rejected.solved
            damaged = grade(case, expected.replace(case.job.preserved["ref"], "omitted"))
            assert damaged.decision and not damaged.retained and not damaged.solved
