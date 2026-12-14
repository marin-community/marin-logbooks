# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned V2 worker extension. Install after initialization and graph capture."""

import os

from vllm.distributed.parallel_state import get_ep_group
from vllm.v1.worker.gpu_worker import Worker

from .tree_observe import Observer


class TreeWorker(Worker):
    observer = None

    def execute_model(self, scheduler_output):
        if self.observer is None:
            if not self.use_v2_model_runner:
                raise ValueError("Requires V2")
            self.observer = Observer(
                self.model_runner.rejection_sampler,
                self.device,
                os.environ["MOCHI_TREE_DIR"],
                get_ep_group().rank_in_group,
            )
            self.observer.install()
        return super().execute_model(scheduler_output)
