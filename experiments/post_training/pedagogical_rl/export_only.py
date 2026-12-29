# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A checkpointer that writes nothing, for short runs that keep only their Hugging Face export.

The trainer always saves full model and optimizer state at the end, about six times the size of the export.
"""

from dataclasses import dataclass

from levanter.checkpoint import Checkpointer, CheckpointerConfig


class ExportOnlyCheckpointer(Checkpointer):
    def on_step(self, **_) -> None:
        pass

    def save_preemption_checkpoint(self, **_) -> None:
        pass


@dataclass
class ExportOnlyCheckpointerConfig(CheckpointerConfig):
    def create(self, run_id, *, metadata=None) -> Checkpointer:
        return ExportOnlyCheckpointer(
            base_path=self.expanded_path(run_id), save_interval=None, step_policies=[], metadata=metadata
        )
