# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resource and deadline bounds for the TP1 EP16 serving-only probe."""

from dataclasses import dataclass

ARMS = ("tp1", "tp1ds2")
WINDOWS = {"85": (85,), "128": (128,), "both": (85, 128)}
PARENT_CAP = 1660
# Deadline starts at Python parent entry. Reserve time for parent setup and post-worker cleanup.
MEASUREMENT_BUDGET = PARENT_CAP - 170
DRAIN_RESERVE = 420
SETTLE_RESERVE = 35


@dataclass(frozen=True)
class Schedule:
    """All timestamps here use the worker's monotonic clock."""

    stop_admissions: float
    finish_drain: float
    finish_measurement: float

    @classmethod
    def from_remaining(cls, now, remaining):
        end = now + min(MEASUREMENT_BUDGET, remaining)
        drain = end - SETTLE_RESERVE
        stop = drain - DRAIN_RESERVE
        if stop <= now:
            raise TimeoutError("Insufficient time for a complete measurement and drain")
        return cls(stop, drain, end)
