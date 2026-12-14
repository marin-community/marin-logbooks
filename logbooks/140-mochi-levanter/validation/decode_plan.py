# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Same checkpoint, EP16 and TP1. The two servers run sequentially."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Arm:
    proposals: int
    gpus: int = 16
    backend: str = "triton"

    @property
    def hosts(self):
        return self.gpus // 4


ARMS = {"tp1ds4": Arm(4), "tp1": Arm(0)}
