# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the fixed-fraction matched control and delayed switch commands.

    uv run python -m logbooks.169-mochiko-context.fractional_split --size d1024

Each total is 128/754 of the nominal 262K phase, rounded to an even update.
Convert the exact fractions of that total to 65K updates by analytic FLOPs
before rounding. The matched mean and split mean share their first three
checkpoints. Reuse the existing d1536 arms. Training commands are dry plans.
For scoring, set CORPUS, MATCHED_OUT and SPLIT_OUT separately for each width.
Add --cut to print only the masked final leg and its aligned mean. This
uses the original three 65K saves and scores with full history. Set CUT_OUT
for the separate score file.
"""

import argparse

from .direct_262 import BUDGETS
from .matched_continuation import D2048_65K_VERSION, offsets
from .opportunity_262 import _flops_per_update
from .split_plan import (
    FRACTIONAL_CUT,
    FRACTIONAL_MATCHED,
    FRACTIONAL_OFFSETS,
    FRACTIONAL_SPLIT,
    FRACTIONAL_TARGETS,
    fractional_steps,
)
from .train import LCE_65K, LCE_262K, PUBLISHED_PREFIX


def training_commands(size: str) -> tuple[str, str]:
    """Return the 65K and 262K training commands for the registered trajectory."""
    base = (
        f"uv run python -m logbooks.169-mochiko-context.train --version {D2048_65K_VERSION} "
        f"--wandb-mode offline --size {size} --long-weight 16"
    )
    if size == "d2048":
        base += " --accelerator GB200"
    matched = f"{base} --phase 65k --direct-from-4k --attention growing --resume-control"
    switch = f"{base} --phase 262k --attention inherit --updates {FRACTIONAL_TARGETS[size] // 2}"
    saves = FRACTIONAL_OFFSETS[size]
    if size == "d1536":
        # Reproduce both existing artifact hashes, including their extra saves.
        saves = offsets(size)
        matched += " --mesh 4 4"
        switch += " --from-matched-65k 64 --at-update 8 --at-update 16 --at-update 32"
    else:
        switch += " --from-fractional-65k"
    matched += "".join(f" --at-update {n}" for n in saves[:-1])
    return f"{matched} --updates {saves[-1]}", switch


def mean_command(size: str, *, split: bool) -> str:
    """Return the native inherited-attention scorer command for one four-save mean."""
    pilot = (FRACTIONAL_SPLIT if split else FRACTIONAL_MATCHED)[size]
    steps = fractional_steps(size, split=split)
    return _score_command(size, pilot, steps, "SPLIT_OUT" if split else "MATCHED_OUT")


def _score_command(size: str, pilot: str, steps: tuple[int, ...], out: str) -> str:
    checkpoint = f"{PUBLISHED_PREFIX}/grug/{pilot}/{D2048_65K_VERSION}/checkpoints/step-{steps[-1]}"
    return (
        f'uv run python -m logbooks.169-mochiko-context.temporal_mean --corpus "$CORPUS" --out "${out}" '
        f"--size {size} --stage ctx262k --qk 1.48 --log-scale 16384 .2 1 --checkpoint {checkpoint} "
        f"--steps {' '.join(map(str, steps))}"
    )


def cut_commands(size: str) -> tuple[str, str]:
    """Return training and full-history scoring for the boundary control after the handoff."""
    _, switch = training_commands(size)
    score = _score_command(size, FRACTIONAL_CUT[size], fractional_steps(size, split=True), "CUT_OUT")
    return f"{switch} --history chunks65k", score


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=FRACTIONAL_TARGETS, required=True)
    parser.add_argument("--cut", action="store_true")
    args = parser.parse_args()
    size = args.size
    total = FRACTIONAL_TARGETS[size]
    short, long = (_flops_per_update(size, phase) for phase in (LCE_65K, LCE_262K))
    saves = tuple(round(total * long / (short * k)) for k in (8, 4, 2, 1))
    if total != 2 * round(BUDGETS[size] * 64 / 754) or saves != FRACTIONAL_OFFSETS[size]:
        raise ValueError(f"Training budgets or FLOP model changed for {size}")
    matched = saves[-1] * short
    split = saves[-2] * short + total // 2 * long
    print(f"# {size} nominal {total}/{BUDGETS[size]} updates, split/matched analytic FLOPs {split / matched:.7f}")
    if args.cut:
        print(f"# Reuse {FRACTIONAL_MATCHED[size]} through step {fractional_steps(size, split=True)[-2]}")
        print(f"# {FRACTIONAL_CUT[size]}")
        print(*cut_commands(size), sep="\n")
        return
    if size == "d1536":
        print("# Reuse both existing d1536 artifacts")
    for command, pilot in zip(training_commands(size), (FRACTIONAL_MATCHED[size], FRACTIONAL_SPLIT[size]), strict=True):
        print(f"# {pilot}")
        print(command)
    print(mean_command(size, split=False))
    print(mean_command(size, split=True))


if __name__ == "__main__":
    main()
