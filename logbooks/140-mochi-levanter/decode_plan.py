# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded comparisons on the original TP1 workload."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Arm:
    gpus: int = 16
    proposals: int = 0
    backend: str = "triton"

    @property
    def hosts(self) -> int:
        return self.gpus // 4


ARMS = {
    "tp1": Arm(),
    "tp2": Arm(),
    "tp1ds": Arm(proposals=4),
    "tp2ds": Arm(proposals=4),
    "tp1ds2": Arm(proposals=2),
    "tp1ds4": Arm(proposals=4),
    "tp1ds8": Arm(proposals=8),
    "tp1ep8": Arm(gpus=8),
    "tp1ep8ds2": Arm(gpus=8, proposals=2),
    "tp1ep8ds4": Arm(gpus=8, proposals=4),
    "tp1ep8ds8": Arm(gpus=8, proposals=8),
    "tp1cutlass": Arm(backend="flashinfer_cutlass"),
    "tp1ep8cutlass": Arm(gpus=8, backend="flashinfer_cutlass"),
}
