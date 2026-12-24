# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Direct trajectories that switch between 65K and 262K at half the total training FLOPs."""

from .matched_continuation import DIRECT_65K, offsets

# Key by width and total nominal cost in equivalent 262K updates. Only
# the second half is in this artifact. The first half is a matched 65K save.
SPLIT_PILOTS = {
    ("d768", 64): "cg169-d768-262k-x16-32-matched65u32-inherit-3c4539a5",
    ("d1024", 64): "cg169-d1024-262k-x16-32-matched65u32-inherit-dcb7813a",
    ("d1536", 64): "cg169-d1536-262k-x16-32-matched65u32-inherit-6a7232e0",
    ("d2048", 64): "cg169-d2048-262k-x16-32-matched65u32-inherit-gb200-2b23224e",
    ("d1536", 128): "cg169-d1536-262k-x16-64-matched65u64-inherit-7a60cf02",
    ("d2048", 128): "cg169-d2048-262k-x16-64-matched65u64-inherit-gb200-1b91871a",
}

# Reverse the 64-unit split. The 65K leg repeats the matched 8/16/32 saves
# plus one earlier save for the four-checkpoint mean over this final leg.
REVERSE_HANDOFF = 32
REVERSE_PILOTS = {
    "d768": "cg169-d768-65k-x16-83-direct262u32-growing-622265fb",
    "d1024": "cg169-d1024-65k-x16-85-direct262u32-growing-cdd85e3e",
    "d1536": "cg169-d1536-65k-x16-82-direct262u32-growing-n4cp4-d11a3f89",
    "d2048": "cg169-d2048-65k-x16-76-direct262u32-growing-gb200-1164dc1a",
}
_FOUR_EQUIVALENT = {"d768": 10, "d1024": 11, "d1536": 10, "d2048": 10}


def reverse_offsets(size: str) -> tuple[int, ...]:
    """65K saves relative to the direct 262K checkpoint at update 32."""
    return (_FOUR_EQUIVALENT[size], *offsets(size)[:3])


def reverse_steps(size: str) -> tuple[int, ...]:
    """Absolute checkpoint steps for averaging the reverse split's final leg."""
    start = DIRECT_65K[size][1] + REVERSE_HANDOFF
    return tuple(start + n for n in reverse_offsets(size))
