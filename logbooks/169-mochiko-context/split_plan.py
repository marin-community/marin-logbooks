# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Direct trajectories that switch between 65K and 262K at half the total training FLOPs."""

from .matched_continuation import DIRECT_65K, MATCHED_PILOTS, offsets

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

# Round 128/754 of each nominal phase to an even update count. Match the
# four 65K saves at exact eighth, quarter, half and full analytic FLOPs.
FRACTIONAL_TARGETS = {"d768": 16, "d1024": 44, "d1536": 128, "d2048": 312}
FRACTIONAL_MATCHED = {
    "d768": "cg169-d768-65k-x16-298-direct4k-growing-matched-from256-618769e6",
    "d1024": "cg169-d1024-65k-x16-629-direct4k-growing-matched-from512-222c09e1",
    "d1536": MATCHED_PILOTS["d1536"],
    "d2048": "cg169-d2048-65k-x16-4841-direct4k-growing-gb200-matched-from4096-f865cc0c",
}
FRACTIONAL_SPLIT = {
    "d768": "cg169-d768-262k-x16-8-fraction65u8-inherit-bab1a6fd",
    "d1024": "cg169-d1024-262k-x16-22-fraction65u22-inherit-eb6cdc81",
    "d1536": SPLIT_PILOTS["d1536", 128],
    "d2048": "cg169-d2048-262k-x16-156-fraction65u156-inherit-gb200-9774219a",
}
# Identical 65K handoff, update counts and final data stream. Only the
# training mask in the 262K leg gains boundaries every 65,536 inputs.
FRACTIONAL_CUT = {
    "d768": "cg169-d768-262k-x16-8-fraction65u8-inherit-chunks65k-eaa9a373",
    "d1024": "cg169-d1024-262k-x16-22-fraction65u22-inherit-chunks65k-931a850c",
    "d1536": "cg169-d1536-262k-x16-64-matched65u64-inherit-chunks65k-4a5d4981",
    "d2048": "cg169-d2048-262k-x16-156-fraction65u156-inherit-chunks65k-gb200-d350c12e",
}
FRACTIONAL_OFFSETS = {
    "d768": (5, 10, 21, 42),
    "d1024": (15, 29, 58, 117),
    "d1536": offsets("d1536")[1:],
    "d2048": (93, 186, 372, 745),
}


def fractional_steps(size: str, *, split: bool) -> tuple[int, ...]:
    """Return the four absolute saves for the width-scaled control or delayed switch."""
    saves = tuple(DIRECT_65K[size][1] + n for n in FRACTIONAL_OFFSETS[size])
    return (*saves[:-1], saves[-2] + FRACTIONAL_TARGETS[size] // 2) if split else saves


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
