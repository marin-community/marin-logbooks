# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the 65K continuation command and absolute saves for the 262K mean controls.

    uv run python -m logbooks.169-mochiko-context.matched_continuation --size d1536

For each 262K save, use the nearest whole number of extra 65K updates by
Grug's analytic training FLOPs. The larger two widths also save a fifth
checkpoint for the overlapping 16/32/64/128 window. Actual elapsed times
and attention work on packed documents may differ.
"""

import argparse

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, LCE_262K

from .opportunity_262 import _flops_per_update
from .train import D2048_65K_VERSION, DIRECT_65K

MATCHED_PILOTS = {
    "d768": "cg169-d768-65k-x16-422-direct4k-growing-matched-from256-4b70e260",
    "d1024": "cg169-d1024-65k-x16-682-direct4k-growing-matched-from512-547a8914",
    "d1536": "cg169-d1536-65k-x16-1991-direct4k-growing-n4cp4-matched-from1664-36cfc5ce",
    "d2048": "cg169-d2048-65k-x16-4401-direct4k-growing-gb200-matched-from4096-bc9ae541",
}


def offsets(size: str) -> tuple[int, ...]:
    """Return the 65K save offsets from the registered direct checkpoint."""
    targets = (8, 16, 32, 64, 128) if size in ("d1536", "d2048") else (8, 16, 32, 64)
    short = _flops_per_update(size, LCE_65K)
    long = _flops_per_update(size, LCE_262K)
    return tuple(round(t * long / short) for t in targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=MATCHED_PILOTS, required=True)
    size = parser.parse_args().size
    saves = offsets(size)
    restore = DIRECT_65K[size][1]
    layout = {"d1536": " --mesh 4 4", "d2048": " --accelerator GB200"}.get(size, "")
    intermediate = " ".join(f"--at-update {n}" for n in saves[:-1])
    print(
        f"uv run python -m logbooks.169-mochiko-context.train --version {D2048_65K_VERSION} --wandb-mode offline "
        f"--size {size}{layout} --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control "
        f"{intermediate} --updates {saves[-1]}"
    )
    print("Expected artifact", MATCHED_PILOTS[size])
    for i in range(len(saves) - 3):
        print("Temporal mean --steps", *(restore + n for n in saves[i : i + 4]))


if __name__ == "__main__":
    main()
