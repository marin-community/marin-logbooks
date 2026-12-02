# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Both checkpoint phases must fit a single scarce resource reservation."""

import pytest
import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from experiments.post_training.structure_closure.placement import checkpoint_placement


@ray.remote(num_cpus=1)
class Phase:
    def ready(self):
        return True


@pytest.mark.parametrize("fail", [False, True])
def test_save_export_reuses_and_releases_one_reservation(fail):
    ray.init(num_cpus=1, include_dashboard=False, object_store_memory=80 * 2**20)
    try:
        try:
            with checkpoint_placement([{"CPU": 1}], timeout=15) as group:
                strategy = PlacementGroupSchedulingStrategy(placement_group=group)
                saving = Phase.options(scheduling_strategy=strategy).remote()
                assert ray.get(saving.ready.remote(), timeout=15)
                ray.kill(saving)
                exporting = Phase.options(scheduling_strategy=strategy).remote()
                assert ray.get(exporting.ready.remote(), timeout=15)
                if fail:
                    raise RuntimeError("export failed")
                ray.kill(exporting)
        except RuntimeError as error:
            assert fail and str(error) == "export failed"
        # No CPU is available outside the reservation until the context releases it.
        after = Phase.remote()
        assert ray.get(after.ready.remote(), timeout=15)
        ray.kill(after)
    finally:
        ray.shutdown()
