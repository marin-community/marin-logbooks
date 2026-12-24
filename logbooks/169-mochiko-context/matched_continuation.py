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

D2048_65K_VERSION = "2026.12.23"
# All direct 16x growing parents use the same archive version. Each absolute step
# names a permanent save in the specified artifact, including interior saves.
DIRECT_65K = {
    "d768": ("grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318", 11_676),
    "d1024": ("grug/cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf", 31_064),
    "d1536": ("grug/cg169-d1536-65k-x16-2560-direct4k-growing-n4cp4-from768-28e69004", 92_431),
    "d2048": ("grug/cg169-d2048-65k-x16-4096-direct4k-growing-gb200-from2048-8d8ebbf4", 224_884),
}

MATCHED_PILOTS = {
    "d768": "cg169-d768-65k-x16-422-direct4k-growing-matched-from256-4b70e260",
    "d1024": "cg169-d1024-65k-x16-682-direct4k-growing-matched-from512-547a8914",
    "d1536": "cg169-d1536-65k-x16-1991-direct4k-growing-n4cp4-matched-from1664-36cfc5ce",
    "d2048": "cg169-d2048-65k-x16-4401-direct4k-growing-gb200-matched-from4096-bc9ae541",
}

# Pin the permanent saves. Each offset is the nearest whole 65K update
# for the corresponding 262K budget, checked against Grug's FLOP model.
# The optional fifth save is the 128-update comparison endpoint.
HANDOFF_UPDATES = (8, 16, 32, 64)
_OFFSETS = {
    "d768": (21, 42, 83, 166),
    "d1024": (21, 42, 85, 170),
    "d1536": (20, 41, 82, 164, 327),
    "d2048": (19, 38, 76, 153, 305),
}


def offsets(size: str) -> tuple[int, ...]:
    """Return the 65K save offsets from the registered direct checkpoint."""
    return _OFFSETS[size]


def handoff_step(size: str, equivalent_updates: int) -> int:
    """Resolve the absolute 65K restore step for a delayed transition to 262K."""
    if size not in MATCHED_PILOTS or equivalent_updates not in HANDOFF_UPDATES:
        raise ValueError("--from-matched-65k requires a registered 8/16/32/64 save at d768 through d2048")
    return DIRECT_65K[size][1] + offsets(size)[HANDOFF_UPDATES.index(equivalent_updates)]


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
