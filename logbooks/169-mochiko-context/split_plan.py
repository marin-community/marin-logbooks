# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Direct trajectories that switch from 65K to 262K at half the total training FLOPs."""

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
