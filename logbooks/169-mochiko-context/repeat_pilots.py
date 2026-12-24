# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Direct 262K data repeats, paired by width and seed at 8, 16, 32 and 64 updates.

Use train --phase 262k --from-direct-65k --long-weight 16 --attention inherit
--updates 64 --at-update 8 --at-update 16 --at-update 32 --data-seed SEED
--history document (full) or --history chunks65k (cut). Use GB200 at d2048.
"""

from .chunk_boundary import CUT_PILOTS
from .direct_262 import PILOTS
from .train import DIRECT_262_SEED as ORIGINAL_SEED
from .train import REPEAT_SEEDS

REPEAT_PILOTS = {
    ("d768", 262145, "full"): "cg169-d768-262k-x16-64-direct65-inherit-70ec4481",
    ("d768", 262145, "cut"): "cg169-d768-262k-x16-64-direct65-inherit-chunks65k-ccd37977",
    ("d768", 262146, "full"): "cg169-d768-262k-x16-64-direct65-inherit-c4da5e1d",
    ("d768", 262146, "cut"): "cg169-d768-262k-x16-64-direct65-inherit-chunks65k-30ff5b9a",
    ("d1024", 262145, "full"): "cg169-d1024-262k-x16-64-direct65-inherit-430f1254",
    ("d1024", 262145, "cut"): "cg169-d1024-262k-x16-64-direct65-inherit-chunks65k-0a14a0e4",
    ("d1024", 262146, "full"): "cg169-d1024-262k-x16-64-direct65-inherit-31e16d90",
    ("d1024", 262146, "cut"): "cg169-d1024-262k-x16-64-direct65-inherit-chunks65k-37da7fd5",
    ("d1536", 262145, "full"): "cg169-d1536-262k-x16-64-direct65-inherit-1bd256f9",
    ("d1536", 262145, "cut"): "cg169-d1536-262k-x16-64-direct65-inherit-chunks65k-14929425",
    ("d1536", 262146, "full"): "cg169-d1536-262k-x16-64-direct65-inherit-5c17f79e",
    ("d1536", 262146, "cut"): "cg169-d1536-262k-x16-64-direct65-inherit-chunks65k-21f908cd",
    ("d2048", 262145, "full"): "cg169-d2048-262k-x16-64-direct65-inherit-gb200-c1b4af9c",
    ("d2048", 262145, "cut"): "cg169-d2048-262k-x16-64-direct65-inherit-chunks65k-gb200-c52d79d5",
    ("d2048", 262146, "full"): "cg169-d2048-262k-x16-64-direct65-inherit-gb200-3290f584",
    ("d2048", 262146, "cut"): "cg169-d2048-262k-x16-64-direct65-inherit-chunks65k-gb200-1c83699c",
}


def repeat_pilot(size: str, seed: int, arm: str) -> str:
    """Resolve the run that owns the four saves for this width, seed and history rule."""
    if seed == ORIGINAL_SEED:
        return {"full": PILOTS, "cut": CUT_PILOTS}[arm][size]
    if seed not in REPEAT_SEEDS:
        raise ValueError(f"Unregistered 262K repeat seed {seed}")
    return REPEAT_PILOTS[size, seed, arm]
