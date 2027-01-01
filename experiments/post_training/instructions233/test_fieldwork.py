# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import random
from dataclasses import replace

import pytest

from experiments.post_training.instructions233 import fieldwork, live, shell_practice


@pytest.mark.parametrize("workflow", fieldwork.WORKFLOWS)
def test_counterfactual_revision_fails_despite_identical_initial_delivery(workflow):
    factory = live.ShellSimMachineFactory()
    cases = [workflow(random.Random(922), 0, side) for side in (False, True)]
    for case, opposite in [cases, cases[::-1]]:
        asyncio.run(shell_practice.demonstrate(factory, case))
        with pytest.raises(ValueError, match="Invalid demonstration"):
            asyncio.run(shell_practice.demonstrate(factory, replace(case, followup=opposite.followup)))


def test_bike_exception_uses_source_data_and_maintains_the_revised_cutoff():
    for accept in [False, True]:
        case = fieldwork.rentals(random.Random(922), 0, accept).task
        times = [int(row.split()[1]) for row in case.source.splitlines()]
        limit = int(case.requests[1].split("above ")[1].split()[0])
        threshold = int(case.requests[1].split("exceeded ")[1].split()[0])
        assert (max(times) > threshold) == accept
        assert int(case.reports[1]) == sum(t > limit for t in times) - int(accept)
